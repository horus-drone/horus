from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import time

import httpx
import numpy as np
import pytest

from horus.commander.server import create_app
from horus.config import HorusConfig
from horus.events import EventBus
from horus.mcp_client import call_json, open_session
from horus.mcp_server.server import create_application, create_mcp
from horus.autonomy.control_mode_manager import ControlModeManager
from horus.autonomy.event_logger import AutonomyEventLogger
from horus.autonomy.flight_controller import AutonomyFlightController
from horus.autonomy.grounding_service import (
    LocateTargetResult,
    MockGroundingProvider,
    VerifyTargetResult,
)
from horus.autonomy.skills import AutonomySkills
from horus.autonomy.vision_engine import TrackedTarget, VisionSnapshot
from horus.studio.settings import StudioSettingsStore
from horus.studio.supervisor import StudioSupervisor
from tests.fakes import FakeFlight, FakeGimbal


class _FakeVision:
    def __init__(self, environment_mode: str = "indoor", **_kw) -> None:
        self._env = environment_mode
        self._locked: TrackedTarget | None = None
        self._phase = "idle"
        self._note = ""
        self.unloaded = False
        self._clearance_m: float | None = 8.0
        self._snap = VisionSnapshot(
            frame_id=1,
            timestamp=time.monotonic(),
            bgr_frame=np.zeros((240, 320, 3), dtype=np.uint8),
            locked_target=None,
            advisory_obstacle_m=2.5,
            clearance_m=8.0,
            depth_map_m=None,
            perception_latency_ms=12.0,
            vision_fps=42.0,
            depth_fps=14.0,
            environment_mode="indoor",
        )

    def start(self) -> None:
        self.unloaded = False

    def unload(self) -> dict[str, float]:
        self.unloaded = True
        return {"vram_before_mb": 190.0, "vram_after_mb": 0.0}

    def set_environment_mode(self, mode: str) -> str:
        self._env = "outdoor" if mode == "outdoor" else "indoor"
        return self._env

    def set_hud_state(self, phase: str, note: str = "") -> None:
        self._phase = phase
        self._note = note

    def lock_bbox(
        self,
        bbox_norm: tuple[float, float, float, float],
        description: str,
        *,
        point_norm=None,
        bgr_frame=None,
        init_frame_bgr=None,
    ) -> TrackedTarget:
        cx = 0.5 * (bbox_norm[0] + bbox_norm[2])
        cy = 0.5 * (bbox_norm[1] + bbox_norm[3])
        t = TrackedTarget(
            track_id=1,
            description=description,
            bbox_norm=bbox_norm,
            bbox_xyxy=(bbox_norm[0] * 320, bbox_norm[1] * 240, bbox_norm[2] * 320, bbox_norm[3] * 240),
            center_norm=(cx, cy),
            area_frac=0.08,
            tracking_score=0.92,
            distance_m=2.5,
            bearing_deg=(cx - 0.5) * 100.0,
            health="healthy",
        )
        self._locked = t
        self._snap.locked_target = t
        return t

    def lock_target(
        self,
        description: str,
        *,
        point_norm=None,
        bbox_norm=None,
        bgr_frame=None,
        init_frame_bgr=None,
    ) -> TrackedTarget:
        if bbox_norm is None:
            px, py = point_norm if point_norm is not None else (0.5, 0.5)
            bbox_norm = (
                max(0.0, px - 0.06),
                max(0.0, py - 0.10),
                min(1.0, px + 0.06),
                min(1.0, py + 0.10),
            )
        return self.lock_bbox(
            bbox_norm,
            description,
            point_norm=point_norm,
            bgr_frame=bgr_frame,
            init_frame_bgr=init_frame_bgr,
        )

    def clear_lock(self) -> None:
        self._locked = None
        self._snap.locked_target = None

    def locked_target(self) -> TrackedTarget | None:
        return self._locked

    def locked_track_id(self) -> int | None:
        return self._locked.track_id if self._locked is not None else None

    def render_hud_snapshot_jpeg(self, **_kw) -> bytes:
        from horus.autonomy.vision_engine import render_target_snapshot_jpeg

        return render_target_snapshot_jpeg(self._snap.bgr_frame, self._locked, phase=self._phase or "idle")

    def push_frame(self, *a, **kw) -> None:
        pass

    def latest_snapshot(self) -> VisionSnapshot:
        self._snap.timestamp = time.monotonic()
        self._snap.clearance_m = self._clearance_m
        self._snap.locked_target = self._locked
        return self._snap

    def pin_frame(self, frame_id: int) -> bool:
        return True

    def stats(self) -> dict:
        return {
            "vision_fps": 42.0,
            "depth_fps": 14.0,
            "perception_latency_ms": 12.0,
            "vram_mb": 0.0,
            "depth_residency_mode": "both_resident",
            "environment_mode": self._env,
            "locked_track_id": self._locked.track_id if self._locked else None,
            "tracking_score": self._locked.tracking_score if self._locked else None,
            "tracking_health": self._locked.health if self._locked else None,
            "hud_phase": self._phase,
            "hud_note": self._note,
            "advisory_obstacle_m": self._snap.advisory_obstacle_m,
            "clearance_m": self._clearance_m,
        }


class _DummyExecutor:
    def note_supervisor_contact(self) -> None:
        pass

    def get_state(self) -> dict:
        return {"state": "idle"}

    def hold(self, source: str = "mcp") -> dict:
        return {"state": "HOLDING", "source": source}


def test_mode_switching_mcp_tool_visibility_and_look_around(serve, tmp_path: Path, monkeypatch) -> None:
    from horus.autonomy.skills import AutonomySkills

    monkeypatch.setattr(ControlModeManager, "readiness", lambda self: {"ready": True})
    # The fake airframe does not move, so skip the real 90-degree turn waits between panorama views.
    monkeypatch.setattr(AutonomySkills, "_yaw_step", lambda self, cancel, step: None)
    store = StudioSettingsStore(tmp_path)
    flight = FakeFlight(mode="GUIDED", armed=True)
    bus = EventBus()
    grounding = MockGroundingProvider(available=True)
    mgr = ControlModeManager(
        flight,
        executor=_DummyExecutor(),
        event_bus=bus,
        settings_store=store,
        initial_mode="classic",
        grounding_provider=grounding,
        vision_factory=lambda **kw: _FakeVision(**kw),
    )
    mcp = create_mcp(HorusConfig(), _DummyExecutor(), flight, None, event_bus=bus, control_mode_manager=mgr)
    monkeypatch.delenv("HORUS_MCP_PILOT_TOKEN", raising=False)
    monkeypatch.delenv("HORUS_MCP_PLANNER_TOKEN", raising=False)
    board = serve(create_application(mcp, token="main-tok"))

    async def _check():
        async with open_session(board.url, "main-tok") as session:
            classic_tools = {t.name for t in (await session.list_tools()).tools}
            assert "goto" in classic_tools
            assert "approach_target" not in classic_tools
            assert "look_around" not in classic_tools

            # Calling Robotics tool in Classic Mode returns wrong_mode
            wrong = await session.call_tool("approach_target", {"description": "man in red shirt"})
            data = json.loads(wrong.content[0].text)
            assert data["status"] == "error"
            assert data["error_kind"] == "wrong_mode"
            assert "Classic Agent Mode is running" in data["message"]
            assert "ask the operator" in data["message"]
            assert "take_off" in data["message"]

            # Switch to Autonomous Vision Mode
            sw = mgr.switch_mode("autonomy")
            assert sw["ok"] is True
            rob_tools = {t.name for t in (await session.list_tools()).tools}
            assert {"look_around", "locate_and_lock", "approach_target", "goto", "move", "turn", "look"} <= rob_tools
            assert "lock_nearest" not in rob_tools

            # look_around makes 0 cloud calls and returns 4 views
            calls_before = grounding.calls_mission
            la = await call_json(session, "look_around", {"num_views": 4})
            assert la["status"] == "success"
            assert la["cloud_calls"] == 0
            assert len(la["views"]) == 4
            assert all("frame_id" in view for view in la["views"])
            assert grounding.calls_mission == calls_before

            # Switch back to Classic Mode
            back = mgr.switch_mode("classic")
            assert back["ok"] is True
            assert back["vram_after_mb"] == 0.0
            restored = {t.name for t in (await session.list_tools()).tools}
            assert "goto" in restored
            assert "approach_target" not in restored

    asyncio.run(_check())


def test_vision_tools_explain_missing_prerequisites_instead_of_wrong_mode(
    serve, tmp_path: Path, monkeypatch
) -> None:
    # Autonomous Vision Mode is selected but cannot start (no CUDA GPU, SAM 2.1 missing).
    # The camera tools must say so, not claim Classic Agent Mode is running.
    monkeypatch.setattr(
        ControlModeManager,
        "readiness",
        lambda self: {
            "ready": False,
            "items": [
                {"id": "cuda", "label": "CUDA GPU", "ok": False},
                {"id": "sam2", "label": "DAM4SAM (SAM 2.1)", "ok": False},
                {"id": "depth_indoor", "label": "Indoor depth model", "ok": True},
            ],
        },
    )
    flight = FakeFlight(mode="GUIDED", armed=True)
    bus = EventBus()
    mgr = ControlModeManager(
        flight,
        executor=_DummyExecutor(),
        event_bus=bus,
        settings_store=StudioSettingsStore(tmp_path),
        initial_mode="autonomy",
        grounding_provider=MockGroundingProvider(available=True),
        vision_factory=lambda **kw: _FakeVision(**kw),
    )
    assert mgr.control_system == "autonomy"
    assert mgr.skills is None
    assert mgr.last_error == "Autonomous Vision Mode prerequisites missing: CUDA GPU, DAM4SAM (SAM 2.1)"

    mcp = create_mcp(HorusConfig(), _DummyExecutor(), flight, None, event_bus=bus, control_mode_manager=mgr)
    monkeypatch.delenv("HORUS_MCP_PILOT_TOKEN", raising=False)
    monkeypatch.delenv("HORUS_MCP_PLANNER_TOKEN", raising=False)
    board = serve(create_application(mcp, token="main-tok"))

    async def _check():
        async with open_session(board.url, "main-tok") as session:
            for tool, args in (
                ("capture_snapshot", {}),
                ("look_around", {"num_views": 4}),
                ("set_environment_mode", {"mode": "indoor"}),
            ):
                result = await session.call_tool(tool, args)
                data = json.loads(result.content[-1].text)
                assert data["status"] == "error", tool
                assert data["error_kind"] == "vision_unavailable", tool
                message = data["message"]
                assert "Classic Agent Mode" not in message, tool
                assert "could not start" in message
                assert "CUDA GPU, DAM4SAM (SAM 2.1)" in message
                assert "take_off" in message
                assert "Settings -> Flight Control Engine" in message

    asyncio.run(_check())
    mgr.close()


def test_locate_not_found_panorama_wall_skip_stall_and_reanchor(tmp_path: Path, monkeypatch) -> None:
    from horus.autonomy import skills as skills_module
    from horus.autonomy.skills import AutonomySkills

    # The fake airframe does not move: skip panorama turn waits and shorten the stall window.
    monkeypatch.setattr(AutonomySkills, "_yaw_step", lambda self, cancel, step: None)
    monkeypatch.setattr(skills_module, "APPROACH_STALL_WINDOW_S", 0.25)
    flight = FakeFlight(mode="GUIDED", armed=True)
    vision = _FakeVision()
    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    try:
        # 1. Search miss returns not_found + 2x2 panorama, skipping walls < 1.5m outdoor after sector 0
        locate_calls = 0

        def _miss_locate(_jpeg: bytes, _desc: str) -> LocateTargetResult:
            nonlocal locate_calls
            locate_calls += 1
            vision._clearance_m = 1.0  # subsequent sectors see close blank wall outdoors!
            return LocateTargetResult(found=False, reason="not in view", provider="moondream")

        g_miss = MockGroundingProvider(locate_fn=_miss_locate)
        skills_miss = AutonomySkills(vision, g_miss, ctrl)  # type: ignore[arg-type]
        vision._clearance_m = 10.0
        res_miss = skills_miss.locate_and_lock("person in yellow coat", scan_360=True, environment="outdoor")
        assert res_miss["status"] == "not_found"
        assert locate_calls == 1  # sectors 1..5 skipped due to close wall < 1.5m!
        assert res_miss.get("snapshot_jpeg", b"").startswith(b"\xff\xd8\xff")
        assert len(res_miss["views"]) == 4

        # 2. Approach arrives safely and clamps outdoor person standoff (1.5m -> 2.5m), returns annotated snapshot
        ev_logger = AutonomyEventLogger(log_dir=tmp_path / "logs")
        secret = "md_secret_log_check_98765"
        ev_logger.set_redacted_secrets(secret)
        g_ok = MockGroundingProvider(
            locate_fn=lambda _j, d: LocateTargetResult(
                found=True, bbox_norm=(0.40, 0.25, 0.60, 0.75), point_norm=(0.50, 0.50), confidence=0.95, provider="moondream"
            )
        )
        vision._clearance_m = 8.0
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            g_ok,
            ctrl,
            event_callback=ev_logger.emit,
            verify_interval_s=0.0,
        )
        res = skills.approach_target(
            description="man in red shirt",
            stop_distance_m=1.5,
            timeout_s=5.0,
            environment="outdoor",
        )
        assert res["status"] == "success"
        assert res["lock"]["effective_stop_distance_m"] == 2.5
        assert res["lock"]["standoff_clamped"] is True
        assert res.get("snapshot_jpeg", b"").startswith(b"\xff\xd8\xff")

        # 3. Real-world forward stall guard: target stuck at 9.0m while vx > 0.15 -> status == "stalled" after ~5s
        vision._snap.advisory_obstacle_m = 12.0
        vision.lock_bbox((0.40, 0.30, 0.60, 0.70), "far truck")
        assert vision._locked is not None
        vision._locked.distance_m = 9.0
        res_stall = skills.approach_target(
            description="far truck",
            stop_distance_m=3.0,
            timeout_s=7.5,
            environment="outdoor",
        )
        assert res_stall["status"] == "stalled"
        assert res_stall.get("snapshot_jpeg", b"").startswith(b"\xff\xd8\xff")

        # 4. Three consecutive mid-flight verify mismatches trigger one locate_target re-anchor
        vision.clear_lock()
        verify_count = 0
        locate_calls = 0

        def _locate_ok(_j: bytes, _d: str) -> LocateTargetResult:
            nonlocal locate_calls
            locate_calls += 1
            return LocateTargetResult(
                found=True, bbox_norm=(0.42, 0.30, 0.58, 0.70), point_norm=(0.50, 0.50), confidence=0.94, provider="moondream"
            )

        def _verify_reject(_j: bytes, _d: str) -> VerifyTargetResult:
            nonlocal verify_count
            verify_count += 1
            return VerifyTargetResult(match=False, confidence=0.9, reason="drifted", provider="moondream")

        g_re = MockGroundingProvider(locate_fn=_locate_ok, verify_fn=_verify_reject)
        skills_re = AutonomySkills(vision, g_re, ctrl, verify_interval_s=0.08, reanchor_cooldown_s=0.08)  # type: ignore[arg-type]
        vision._locked = TrackedTarget(
            track_id=1,
            description="person in red shirt",
            bbox_norm=(0.42, 0.30, 0.58, 0.70),
            bbox_xyxy=(134, 72, 185, 168),
            center_norm=(0.50, 0.50),
            area_frac=0.06,
            tracking_score=0.92,
            distance_m=2.5,
            health="healthy",
        )
        res_re = skills_re.follow_target(description="person in red shirt", duration_s=0.5, environment="outdoor")
        assert res_re["status"] == "success"
        assert verify_count >= 1
        assert locate_calls >= 1

        ev_logger.emit("grounding_call", f"Called with {secret}", {"key": secret})
        log_text = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8")
        assert secret not in log_text
        assert "[REDACTED]" in log_text
    finally:
        ctrl.close()


def test_robotics_dual_loop_gimbal_lock_and_coupled_body_yaw(tmp_path: Path) -> None:
    flight = FakeFlight(mode="GUIDED", armed=True)
    gimbal = FakeGimbal(pitch_deg=0.0)
    vision = _FakeVision()
    vision.lock_bbox((0.66, 0.50, 0.84, 0.90), "person on the right")
    assert vision._locked is not None
    vision._locked.distance_m = 5.0
    vision._snap.advisory_obstacle_m = 5.0

    body_cmds: list[tuple[float, float, float, float]] = []
    flight.set_velocity_body = lambda vx, vy, vz, yr=0.0: body_cmds.append((vx, vy, vz, yr))  # type: ignore[attr-defined]

    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    ctrl.start()
    try:
        grounding = MockGroundingProvider()
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            grounding,
            ctrl,
            gimbal=gimbal,
            hfov_deg=100.0,
            verify_interval_s=0.0,
        )
        holder: dict = {}

        def _bg():
            holder["res"] = skills.approach_target(description="person on the right", stop_distance_m=2.5, timeout_s=4.0)

        t = threading.Thread(target=_bg, daemon=True)
        t.start()
        time.sleep(0.9)
        skills.stop_and_hover()
        t.join(timeout=2.0)

        assert len(gimbal.points) >= 1
        last_pitch, last_yaw = gimbal.points[-1]
        assert last_pitch < -5.0
        assert last_yaw > 10.0
        assert len(body_cmds) >= 1
        assert any(cmd[3] > 10.0 for cmd in body_cmds)
        assert all(cmd[2] == 0.0 for cmd in body_cmds if abs(last_pitch) < 40.0)
    finally:
        ctrl.close()


def test_studio_system_prompt_endpoint_and_immediate_live_update(tmp_path: Path) -> None:
    store = StudioSettingsStore(tmp_path)
    supervisor = StudioSupervisor(settings_store=store, runs_root=tmp_path / "runs")
    supervisor.update_settings({"control_system": "autonomy"})

    class _FakeBackend:
        provider = "openai"

        def __init__(self) -> None:
            self.system_prompt = "initial prompt"
            self._history = [{"role": "system", "content": "initial prompt"}, {"role": "user", "content": "hi"}]

    class _FakeCommander:
        settings = None
        event_callback = None
        crew = None

        def __init__(self) -> None:
            self.backend = _FakeBackend()

        def bind(self, *a, **kw):
            pass

    cmdr = _FakeCommander()
    supervisor.commander = cmdr
    app = create_app(cmdr, token="laptop-tok", studio=supervisor)

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            g1 = await client.get("/api/studio/system-prompt", headers={"Authorization": "Bearer laptop-tok"})
            assert g1.status_code == 200
            d1 = g1.json()
            assert d1["custom_autonomy"] is None
            assert "HORUS drone" in d1["default_autonomy"]
            assert "capture_snapshot" in d1["default_autonomy"]

            custom = "Custom autonomy prompt: search high before descending."
            p1 = await client.put(
                "/api/studio/system-prompt",
                headers={"Authorization": "Bearer laptop-tok"},
                json={"mode": "autonomy", "prompt": custom},
            )
            assert p1.status_code == 200
            assert p1.json()["custom_autonomy"] == custom
            assert cmdr.backend.system_prompt == custom
            assert cmdr.backend._history[0]["content"] == custom

            # Reset to default
            p2 = await client.put(
                "/api/studio/system-prompt",
                headers={"Authorization": "Bearer laptop-tok"},
                json={"mode": "autonomy", "prompt": None},
            )
            assert p2.status_code == 200
            assert p2.json()["custom_autonomy"] is None
            assert cmdr.backend.system_prompt == p2.json()["default_autonomy"]

    asyncio.run(_run())


def test_set_vocabulary_routes_to_robotics_locate_and_clear() -> None:
    import json
    from types import SimpleNamespace
    from horus.mcp_server.perception import set_vocabulary

    locate_calls: list[tuple[str, bool]] = []
    clear_calls: list[bool] = []
    stop_calls: list[bool] = []

    class _FakeSkills:
        def locate_and_lock(self, *, description: str, scan_360: bool = True, **_kw):
            locate_calls.append((description, scan_360))
            return {
                "status": "success",
                "message": f"Locked {description}",
                "lock": {"description": description, "distance_m": 2.4},
                "snapshot_jpeg": b"fake-jpeg",
            }

    class _FakeVis:
        def clear_lock(self):
            clear_calls.append(True)

        def set_hud_state(self, *a, **kw):
            pass

    class _FakeCMM:
        control_system = "autonomy"
        skills = _FakeSkills()
        vision = _FakeVis()

        def stop_and_hover(self, *, clear_lock: bool = False):
            stop_calls.append(clear_lock)
            if clear_lock:
                self.vision.clear_lock()
            return {"status": "stopped", "message": "hover"}

    ctx = SimpleNamespace(control_mode_manager=_FakeCMM())
    res_lock = json.loads(set_vocabulary(ctx, ["red backpack", "chair"]))  # type: ignore[arg-type]
    assert res_lock["status"] == "success"
    assert res_lock["mode"] == "autonomy"
    assert "snapshot_jpeg" not in res_lock
    assert locate_calls == [("red backpack, chair", False)]

    res_clear = json.loads(set_vocabulary(ctx, []))  # type: ignore[arg-type]
    assert res_clear["cleared"] is True
    assert stop_calls == [True]
    assert clear_calls == [True]


def test_take_off_preserves_target_lock_and_ai_clear_target_lock_tool() -> None:
    import asyncio
    import json
    from types import SimpleNamespace
    from horus.mcp_server.flight import _stop_autonomy_if_active, operator_emergency
    from horus.mcp_server.autonomy import clear_target_lock
    from horus.mcp_server.roles import AUTONOMY_TOOLS

    assert "clear_target_lock" in AUTONOMY_TOOLS

    flight = FakeFlight(mode="GUIDED", armed=True)
    vision = _FakeVision()
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    ctrl.start()
    try:
        vision.lock_bbox((0.40, 0.30, 0.60, 0.70), "red backpack")
        g = MockGroundingProvider()
        skills = AutonomySkills(vision, g, ctrl)  # type: ignore[arg-type]

        class _Mgr:
            control_system = "autonomy"

            def __init__(self):
                self.skills = skills
                self.vision = vision

            def stop_and_hover(self, *, clear_lock: bool = False):
                return skills.stop_and_hover(clear_lock=clear_lock)

            def clear_target_lock(self):
                return skills.clear_target_lock()

            def set_hud_phase(self, phase: str, note: str = ""):
                vision.set_hud_state(phase, note)

        mgr = _Mgr()

        class _FakeExec:
            def hold(self, source: str = "operator"):
                return {"action": "hold", "source": source}

        ctx = SimpleNamespace(control_mode_manager=mgr, executor=_FakeExec())

        # take_off / move / goto stop active skill but MUST preserve the existing visual lock
        _stop_autonomy_if_active(ctx)  # type: ignore[arg-type]
        assert vision.locked_target() is not None
        assert vision.locked_target().description == "red backpack"
        assert vision._phase == "locked"

        # AI agent tool `clear_target_lock` explicitly drops the lock
        cleared = json.loads(asyncio.run(clear_target_lock(ctx)))  # type: ignore[arg-type]
        assert cleared["status"] == "cleared"
        assert vision.locked_target() is None
        assert vision._phase == "idle"

        # Emergency stop (`operator_emergency`) clears both flight and lock
        vision.lock_bbox((0.40, 0.30, 0.60, 0.70), "injured person")
        operator_emergency(ctx, "hold")  # type: ignore[arg-type]
        assert vision.locked_target() is None
    finally:
        ctrl.close()


class _OutOfViewVision(_FakeVision):
    """A fake vision whose locked target stays out_of_view."""

    def lock_bbox(self, *a, **kw) -> TrackedTarget:
        t = super().lock_bbox(*a, **kw)
        t.health = "out_of_view"
        t.tracker_state = "out_of_view"
        t.visible = False
        t.tracking_ok = False
        return t


def test_approach_refuses_an_out_of_view_seed_instead_of_flying(
    tmp_path: Path, monkeypatch
) -> None:
    from horus.autonomy import skills as skills_module

    monkeypatch.setattr(skills_module, "OUT_OF_VIEW_TIMEOUT_S", 0.6)

    flight = FakeFlight(mode="GUIDED", armed=True)
    vision = _OutOfViewVision()
    vision._snap.advisory_obstacle_m = 6.0
    body_cmds: list[tuple[float, float, float, float]] = []
    flight.set_velocity_body = lambda vx, vy, vz, yr=0.0: body_cmds.append((vx, vy, vz, yr))  # type: ignore[attr-defined]

    missed = LocateTargetResult(found=False, reason="not in view", provider="moondream")
    grounding = MockGroundingProvider(locate_fn=lambda _j, _d: missed)

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    try:
        skills = AutonomySkills(vision, grounding, ctrl, hfov_deg=100.0, verify_interval_s=0.0)  # type: ignore[arg-type]
        res = skills.approach_target(
            point=[0.5, 0.5],
            description="person in blue",
            stop_distance_m=3.0,
            timeout_s=5.0,
            environment="outdoor",
        )

        # A seed SAM 2.1 cannot confirm must fail loudly and fly nothing.
        assert res["status"] == "no_lock"
        assert res["cloud_calls"] == 0
        assert "Nothing is flying" in res["message"]
        # The controller may stream zero holds, but it must never command motion.
        assert all(cmd == (0.0, 0.0, 0.0, 0.0) for cmd in body_cmds)
        assert vision.locked_target() is None
    finally:
        ctrl.close()


def test_approach_gimbal_uses_full_travel_not_a_45_degree_clamp(tmp_path: Path) -> None:
    flight = FakeFlight(mode="GUIDED", armed=True)
    gimbal = FakeGimbal(pitch_deg=0.0)
    vision = _FakeVision()
    # Center x = 0.96 -> 0.46 * 120 deg = ~55 deg right of the nose, past the old hard-coded 45 deg.
    vision.lock_bbox((0.93, 0.45, 0.99, 0.55), "person far right")
    assert vision._locked is not None
    vision._locked.distance_m = 6.0
    vision._snap.advisory_obstacle_m = 6.0

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    try:
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            MockGroundingProvider(),
            ctrl,
            gimbal=gimbal,
            hfov_deg=120.0,
            verify_interval_s=0.0,
        )
        holder: dict = {}

        def _bg():
            holder["res"] = skills.approach_target(
                description="person far right", stop_distance_m=2.5, timeout_s=4.0, environment="outdoor"
            )

        t = threading.Thread(target=_bg, daemon=True)
        t.start()
        time.sleep(1.6)
        skills.stop_and_hover()
        t.join(timeout=2.0)

        assert gimbal.points, "the gimbal was pointed"
        assert any(abs(yaw) > 45.0 for _pitch, yaw in gimbal.points)
    finally:
        ctrl.close()


def test_out_of_view_auto_reacquire_anywhere_with_zero_vlm_calls(monkeypatch) -> None:
    """Brief occlusion / out-of-view pauses hover with 0 VLM calls and resumes wherever target re-enters."""
    from horus.autonomy import skills as skills_module

    monkeypatch.setattr(skills_module, "OUT_OF_VIEW_TIMEOUT_S", 4.0)

    flight = FakeFlight(mode="GUIDED", armed=True)
    vision = _FakeVision()
    target = vision.lock_bbox((0.62, 0.45, 0.78, 0.85), "person on the right")
    target.distance_m = 6.0
    vision._snap.advisory_obstacle_m = 8.0

    body_cmds: list[tuple[float, tuple[float, float, float, float]]] = []
    flight.set_velocity_body = lambda vx, vy, vz, yr=0.0: body_cmds.append(  # type: ignore[attr-defined]
        (time.monotonic(), (vx, vy, vz, yr))
    )

    stop = threading.Event()
    started = time.monotonic()
    oov_from = started + 0.15
    back_from = started + 0.55

    def _simulate_oov_then_reentry() -> None:
        while time.monotonic() < oov_from and not stop.is_set():
            time.sleep(0.01)
        target.health = "out_of_view"
        target.tracker_state = "out_of_view"
        target.visible = False
        target.tracking_ok = False
        while time.monotonic() < back_from and not stop.is_set():
            time.sleep(0.02)
        # Re-enters on the opposite corner within arrival standoff -> must finish cleanly with 0 VLM calls
        target.health = "healthy"
        target.tracker_state = "tracking"
        target.visible = True
        target.tracking_ok = True
        target.center_norm = (0.50, 0.50)
        target.bearing_deg = 0.0
        target.distance_m = 3.0

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    th = threading.Thread(target=_simulate_oov_then_reentry, daemon=True)
    th.start()
    try:
        skills = AutonomySkills(vision, MockGroundingProvider(), ctrl, hfov_deg=100.0, verify_interval_s=0.0)  # type: ignore[arg-type]
        res = skills.approach_target(
            description="person on the right", stop_distance_m=3.0, timeout_s=4.0, environment="outdoor"
        )

        assert res["status"] == "success"
        assert res["cloud_calls"] == 0
        oov_cmds = [cmd for ts, cmd in body_cmds if (oov_from + 0.10) <= ts <= (back_from - 0.05)]
        assert oov_cmds, "expected zero-velocity hold commands while out_of_view"
        assert all(cmd == (0.0, 0.0, 0.0, 0.0) for cmd in oov_cmds)
    finally:
        stop.set()
        ctrl.close()


def test_world_frame_gimbal_stabilizes_under_stale_frames_and_body_yaw() -> None:
    """Repeating the same frame_id while the drone yaws must NEVER double-integrate stale pixel error."""
    from horus.flight import Pose

    flight = FakeFlight(Pose(0.0, 0.0, 3.0), mode="GUIDED", armed=True)
    flight._telemetry.heading_deg = 0.0  # type: ignore[attr-defined]
    gimbal = FakeGimbal(pitch_deg=-15.0)
    gimbal.report(-15.0, 0.0, 0.0)
    vision = _FakeVision()
    # Single frame at frame_id=1 sees target 20 deg to the right (dx=+20 deg -> x ~ 0.65 at hfov=101.4)
    vision._snap.capture_heading_deg = 0.0
    vision._snap.capture_gimbal_pitch_deg = -15.0
    vision._snap.capture_gimbal_yaw_deg = 0.0
    target = vision.lock_bbox((0.62, 0.45, 0.68, 0.55), "car")
    target.center_norm = (0.65, 0.50)
    target.distance_m = 12.0
    vision._snap.advisory_obstacle_m = 12.0

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    try:
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            MockGroundingProvider(),
            ctrl,
            gimbal=gimbal,  # type: ignore[arg-type]
            hfov_deg=101.4,
            verify_interval_s=0.0,
        )
        holder: dict = {}

        def _bg():
            holder["res"] = skills.approach_target(
                description="car", stop_distance_m=3.0, timeout_s=4.0, environment="outdoor"
            )

        th = threading.Thread(target=_bg, daemon=True)
        th.start()
        time.sleep(0.30)
        # Body yaws +15 deg toward the target at a realistic 30 deg/s while
        # frame_id is still stale: the gimbal must counter-rotate smoothly
        # by the same amount, never double-integrating the stale pixel error.
        for step in range(1, 11):
            flight._telemetry.heading_deg = float(step * 15 // 10)  # type: ignore[attr-defined]
            time.sleep(0.05)
        time.sleep(0.60)
        skills.stop_and_hover()
        th.join(timeout=2.0)

        yaws = [y for _p, y in gimbal.points]
        assert len(yaws) >= 5
        steps = [abs(yaws[i] - yaws[i - 1]) for i in range(1, len(yaws))]
        assert max(steps) <= 3.5, f"gimbal yaw stepped instantly: {yaws}"
        # No double integration: never jumps to stale-error + body-yaw sums.
        assert max(yaws) <= 25.0
        # Counter-rotation happened: final yaw settles near world 20 deg minus body 15 deg.
        assert 2.0 < yaws[-1] < 12.0
    finally:
        ctrl.close()


def test_rangefinder_fusion_prevents_crashing_when_monocular_depth_overestimates() -> None:
    """When monocular depth reads 9.0m but forward ToF closes to 3.0m, approach must stop at 3.0m."""
    from horus.flight import Pose
    from horus.flight.link import DistanceSensor

    flight = FakeFlight(Pose(0.0, 0.0, 3.0), mode="GUIDED", armed=True)
    flight._telemetry.heading_deg = 0.0  # type: ignore[attr-defined]
    gimbal = FakeGimbal(pitch_deg=-15.0)
    gimbal.report(-15.0, 0.0, 0.0)
    vision = _FakeVision()
    vision._snap.capture_heading_deg = 0.0
    vision._snap.capture_gimbal_pitch_deg = -15.0
    vision._snap.capture_gimbal_yaw_deg = 0.0
    target = vision.lock_bbox((0.46, 0.45, 0.54, 0.55), "person standing")
    # Monocular model wrongly thinks target is 9.0m away!
    target.distance_m = 9.0
    vision._snap.advisory_obstacle_m = 9.0

    # Live forward rangefinder beam closes smoothly from 3.4m to 3.0m
    def _set_rf(dist: float) -> None:
        flight._telemetry.proximity = (  # type: ignore[attr-defined]
            DistanceSensor(0, dist, 0.05, 4.0, "", time.monotonic()),
        )

    _set_rf(3.4)
    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    stop = threading.Event()

    def _rf_step():
        time.sleep(0.15)
        if not stop.is_set():
            _set_rf(3.0)
            while not stop.is_set():
                flight._telemetry.proximity = (  # type: ignore[attr-defined]
                    DistanceSensor(0, 3.0, 0.05, 4.0, "", time.monotonic()),
                )
                time.sleep(0.05)

    th = threading.Thread(target=_rf_step, daemon=True)
    th.start()
    try:
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            MockGroundingProvider(),
            ctrl,
            gimbal=gimbal,  # type: ignore[arg-type]
            hfov_deg=101.4,
            verify_interval_s=0.0,
        )
        res = skills.approach_target(
            description="person standing",
            stop_distance_m=3.0,
            timeout_s=5.0,
            environment="outdoor",
        )
        assert res["status"] == "success"
        assert 2.6 <= res["lock"]["distance_m"] <= 3.4
    finally:
        stop.set()
        ctrl.close()


def test_ekf_motion_prevents_false_stall_and_max_distance_m_stops_near_target() -> None:
    """Advancing EKF pose resets the stall timer even if monocular depth plateaus, and max_distance_m stops safely."""
    from horus.flight import Pose

    flight = FakeFlight(Pose(0.0, 0.0, 3.0), mode="GUIDED", armed=True)
    flight._telemetry.heading_deg = 0.0  # type: ignore[attr-defined]
    gimbal = FakeGimbal(pitch_deg=-15.0)
    gimbal.report(-15.0, 0.0, 0.0)
    vision = _FakeVision()
    vision._snap.capture_heading_deg = 0.0
    vision._snap.capture_gimbal_pitch_deg = -15.0
    vision._snap.capture_gimbal_yaw_deg = 0.0
    target = vision.lock_bbox((0.46, 0.45, 0.54, 0.55), "crate behind rocks")
    target.distance_m = 6.2
    vision._snap.advisory_obstacle_m = 6.2

    stop = threading.Event()

    def _drive_ekf_then_enter_max_range() -> None:
        # Step EKF forward continuously over 1.2s while monocular distance plateaus at 6.2m,
        # then drop distance into max_distance_m=[1.5..5.5]
        for k in range(12):
            if stop.is_set():
                return
            flight._telemetry.pose = Pose(0.55 * (k + 1), 0.0, 3.0)  # type: ignore[attr-defined]
            time.sleep(0.05)
        target.distance_m = 4.8
        vision._snap.advisory_obstacle_m = 4.8

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    th = threading.Thread(target=_drive_ekf_then_enter_max_range, daemon=True)
    th.start()
    try:
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            MockGroundingProvider(),
            ctrl,
            gimbal=gimbal,  # type: ignore[arg-type]
            hfov_deg=101.4,
            verify_interval_s=0.0,
        )
        res = skills.approach_target(
            description="crate behind rocks",
            stop_distance_m=0.4,  # clamped up to >= 1.0m hard floor!
            max_distance_m=5.5,
            timeout_s=5.0,
            environment="outdoor",
        )
        assert res["status"] == "success"
        assert res["lock"]["effective_stop_distance_m"] == 1.0
        assert res["lock"]["effective_max_distance_m"] == 5.5
        assert res["lock"]["standoff_clamped"] is True
        assert 4.2 <= res["lock"]["distance_m"] <= 5.5
    finally:
        stop.set()
        ctrl.close()


def test_critically_damped_gimbal_eliminates_shake_under_quantized_heading_and_jitter() -> None:
    """Sub-2-deg pixel jitter and minor heading noise should produce zero oscillatory gimbal reversals."""
    from horus.flight import Pose

    flight = FakeFlight(Pose(0.0, 0.0, 3.0), mode="GUIDED", armed=True)
    flight._telemetry.heading_deg = 0.0  # type: ignore[attr-defined]
    gimbal = FakeGimbal(pitch_deg=-15.0)
    gimbal.report(-15.0, 0.0, 0.0)
    vision = _FakeVision()
    vision._snap.capture_heading_deg = 0.0
    vision._snap.capture_gimbal_pitch_deg = -15.0
    vision._snap.capture_gimbal_yaw_deg = 0.0
    target = vision.lock_bbox((0.50, 0.45, 0.56, 0.55), "rock target")
    target.distance_m = 10.0
    vision._snap.advisory_obstacle_m = 10.0

    stop = threading.Event()

    def _jitter_frames() -> None:
        fid = 1
        while not stop.is_set():
            fid += 1
            jitter = 0.008 if (fid % 2 == 0) else -0.008  # < 1.2 deg noise around +10 deg offset
            target.center_norm = (0.58 + jitter, 0.50 + jitter)
            vision._snap.frame_id = fid
            flight._telemetry.heading_deg = 0.3 if (fid % 2 == 0) else -0.3  # type: ignore[attr-defined]
            time.sleep(0.06)

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    th = threading.Thread(target=_jitter_frames, daemon=True)
    th.start()
    try:
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            MockGroundingProvider(),
            ctrl,
            gimbal=gimbal,  # type: ignore[arg-type]
            hfov_deg=101.4,
            verify_interval_s=0.0,
        )
        t_run = threading.Thread(
            target=lambda: skills.approach_target(
                description="rock target", stop_distance_m=2.0, timeout_s=4.0, environment="outdoor"
            ),
            daemon=True,
        )
        t_run.start()
        time.sleep(0.55)
        skills.stop_and_hover()
        t_run.join(timeout=2.0)

        yaws = [y for _p, y in gimbal.points]
        assert len(yaws) >= 2
        dy = [yaws[i] - yaws[i - 1] for i in range(1, len(yaws))]
        reversals = sum(1 for i in range(1, len(dy)) if dy[i] * dy[i - 1] < -0.25)
        assert reversals == 0, f"unexpected gimbal reversals under small jitter: {yaws}"
    finally:
        stop.set()
        ctrl.close()


def test_servo_axis_ramps_without_instant_jumps_or_overshoot() -> None:
    from horus.autonomy.skills import _servo_axis_deg

    cmd = 0.0
    vel = 0.0
    positions: list[float] = []
    for _ in range(400):
        cmd, vel = _servo_axis_deg(cmd, vel, 30.0, 0.05, max_vel_deg_s=45.0, max_acc_deg_s2=120.0)
        positions.append(cmd)
    steps = [abs(b - a) for a, b in zip(positions, positions[1:])]
    assert max(steps) <= 45.0 * 0.05 + 1e-9
    assert max(positions) <= 30.001
    assert all(b >= a - 1e-9 for a, b in zip(positions, positions[1:]))
    assert positions[-1] == pytest.approx(30.0, abs=0.05)


def test_high_altitude_approach_uses_horizontal_distance_without_overflying() -> None:
    """At 5.0 m altitude looking -58 deg down, slant=4.8 m > 3.0 m but horiz=2.54 m: must descend, not fly past."""
    from horus.flight import Pose

    flight = FakeFlight(Pose(9.46, 0.0, 5.0), mode="GUIDED", armed=True)
    flight._telemetry.heading_deg = 0.0  # type: ignore[attr-defined]
    gimbal = FakeGimbal(pitch_deg=-58.0)
    gimbal.report(-58.0, 0.0, 0.0)
    vision = _FakeVision(environment_mode="outdoor")
    vision._snap.capture_heading_deg = 0.0
    vision._snap.capture_gimbal_pitch_deg = -58.0
    vision._snap.capture_gimbal_yaw_deg = 0.0
    target = vision.lock_bbox((0.46, 0.45, 0.54, 0.55), "person sitting")
    target.center_norm = (0.5, 0.5)
    # 3D slant range 4.8m at pitch -58 deg => horizontal range 2.54m (already <= 3.0m)
    target.distance_m = 4.8
    vision._snap.advisory_obstacle_m = 6.0

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    try:
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            MockGroundingProvider(),
            ctrl,
            gimbal=gimbal,  # type: ignore[arg-type]
            hfov_deg=101.4,
            verify_interval_s=0.0,
        )
        res = skills.approach_target(
            description="person sitting",
            stop_distance_m=3.0,
            max_distance_m=3.5,
            timeout_s=2.0,
            environment="outdoor",
        )
        # Must stop horizontally (and even gently back up / descend), NEVER drive forward past target
        fwd_cmds = [c[1] for c in flight.commands if c[0] == "velocity"]
        assert max(fwd_cmds, default=0.0) <= 0.05
        assert res["status"] in {"success", "timeout"}
        if res["status"] == "success":
            assert res["lock"]["horizontal_distance_m"] <= 3.5
    finally:
        ctrl.close()


def test_approach_target_max_travel_checkpoint_preserves_lock() -> None:
    """Click-to-fly travel leg pauses at max_travel_m, keeps DAM4SAM lock, and returns snapshot."""
    from horus.flight import Pose

    flight = FakeFlight(Pose(0.0, 0.0, 3.0), mode="GUIDED", armed=True)
    flight._telemetry.heading_deg = 0.0  # type: ignore[attr-defined]
    gimbal = FakeGimbal(pitch_deg=-10.0)
    gimbal.report(-10.0, 0.0, 0.0)
    vision = _FakeVision(environment_mode="outdoor")
    vision._snap.capture_heading_deg = 0.0
    vision._snap.capture_gimbal_pitch_deg = -10.0
    vision._snap.capture_gimbal_yaw_deg = 0.0
    target = vision.lock_bbox((0.46, 0.45, 0.54, 0.55), "building corner")
    target.center_norm = (0.5, 0.5)
    target.distance_m = 25.0
    vision._snap.advisory_obstacle_m = 25.0

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    ctrl.start()
    stop = threading.Event()

    def _advance_pose() -> None:
        step = 0
        while not stop.is_set():
            step += 1
            time.sleep(0.04)
            n = step * 0.45
            flight._telemetry.pose = Pose(n, 0.0, 3.0)  # type: ignore[attr-defined]
            target.distance_m = max(8.0, 25.0 - n)
            vision._snap.advisory_obstacle_m = target.distance_m
            vision._snap.frame_id += 1

    th = threading.Thread(target=_advance_pose, daemon=True)
    th.start()
    try:
        skills = AutonomySkills(
            vision,  # type: ignore[arg-type]
            MockGroundingProvider(),
            ctrl,
            gimbal=gimbal,  # type: ignore[arg-type]
            hfov_deg=101.4,
            verify_interval_s=0.0,
        )
        res = skills.approach_target(
            description="building corner",
            stop_distance_m=3.0,
            max_distance_m=5.0,
            max_travel_m=4.0,
            timeout_s=5.0,
            environment="outdoor",
        )
        assert res["status"] == "checkpoint"
        assert res["traveled_m"] >= 4.0
        assert res["max_travel_m"] == 4.0
        assert res["lock"] is not None and res["lock"]["track_id"] == target.track_id
        assert vision.locked_target() is not None
        assert isinstance(res.get("snapshot_jpeg"), (bytes, bytearray)) and len(res["snapshot_jpeg"]) > 0
    finally:
        stop.set()
        ctrl.close()


def test_world_pose_from_ray_projects_the_fused_target_ray():
    from horus.autonomy.skills import _world_pose_from_ray
    from horus.flight import Pose

    pose = Pose(10.0, 20.0, 3.0)
    # Level, 5 m due north: the target chest is 5 m north at the drone's altitude.
    assert _world_pose_from_ray(pose, 5.0, 0.0, 0.0) == {
        "north_m": 15.0, "east_m": 20.0, "up_m": 3.0,
    }
    # A 10 m ray due east, 45 deg down: 7.07 m east and 7.07 m below the drone.
    assert _world_pose_from_ray(pose, 10.0, 90.0, -45.0) == {
        "north_m": 10.0, "east_m": 27.07, "up_m": -4.07,
    }
    assert _world_pose_from_ray(None, 5.0, 0.0, 0.0) is None
