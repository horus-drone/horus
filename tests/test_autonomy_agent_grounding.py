from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest

from horus.config import HorusConfig
from horus.flight import Pose
from horus.mcp_server import autonomy as autonomy_tools
from horus.mcp_server.roles import AUTONOMY_TOOLS
from horus.mcp_server.server import create_mcp
from horus.autonomy.control_mode_manager import ControlModeManager
from horus.autonomy.flight_controller import AutonomyFlightController
from horus.autonomy.grounding_service import AgentGroundingProvider
from horus.autonomy.skills import (
    AutonomySkills,
    _normalize_agent_coords,
    _normalize_agent_coords_ex,
)
from horus.autonomy.vision_engine import (
    TrackedTarget,
    VisionSnapshot,
    draw_coord_grid,
    render_target_snapshot_jpeg,
)
from horus.studio.settings import StudioSettingsStore
from tests.fakes import FakeFlight, FakeGimbal


class _FakeVision:
    def __init__(
        self,
        *,
        width: int = 320,
        height: int = 240,
        clearance_m: float = 8.0,
        environment_mode: str = "indoor",
        **_kw,
    ) -> None:
        self._env = environment_mode
        self._locked: TrackedTarget | None = None
        self._phase = "idle"
        self._note = ""
        self._clearance_m = clearance_m
        self.lock_calls: list[dict] = []
        self.frame_lookups: list[int] = []
        self._pinned: dict[int, VisionSnapshot] = {}
        self._snap = VisionSnapshot(
            frame_id=7,
            timestamp=time.monotonic(),
            bgr_frame=np.zeros((height, width, 3), dtype=np.uint8),
            locked_target=None,
            advisory_obstacle_m=2.5,
            clearance_m=clearance_m,
            depth_map_m=np.full((height, width), 4.0, dtype=np.float32),
            perception_latency_ms=8.0,
            vision_fps=45.0,
            depth_fps=15.0,
            environment_mode="indoor",
        )

    def start(self) -> None:
        pass

    def load_models(self) -> dict[str, str]:
        return {"status": "ok"}

    def unload(self) -> dict[str, float]:
        return {"vram_before_mb": 0.0, "vram_after_mb": 0.0}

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
        h, w = self._snap.bgr_frame.shape[:2]
        cx = 0.5 * (bbox_norm[0] + bbox_norm[2])
        cy = 0.5 * (bbox_norm[1] + bbox_norm[3])
        self.lock_calls.append({
            "bbox_norm": bbox_norm,
            "point_norm": point_norm,
            "description": description,
            "used_init_frame": init_frame_bgr is not None,
        })
        t = TrackedTarget(
            track_id=len(self.lock_calls),
            description=description,
            bbox_norm=bbox_norm,
            bbox_xyxy=(bbox_norm[0] * w, bbox_norm[1] * h, bbox_norm[2] * w, bbox_norm[3] * h),
            center_norm=(cx, cy),
            area_frac=max(0.01, (bbox_norm[2] - bbox_norm[0]) * (bbox_norm[3] - bbox_norm[1])),
            tracking_score=0.93,
            distance_m=2.0,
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

    def get_frame_by_id(self, frame_id: int):
        self.frame_lookups.append(int(frame_id))
        if int(frame_id) == 999:
            return None
        return self._snap.bgr_frame, self._snap.depth_map_m

    def get_snapshot_by_id(self, frame_id: int):
        fid = int(frame_id)
        if fid in self._pinned:
            return self._pinned[fid]
        if fid == int(self._snap.frame_id):
            return self._snap
        return None

    def clear_lock(self) -> None:
        self._locked = None
        self._snap.locked_target = None

    def locked_target(self) -> TrackedTarget | None:
        return self._locked

    def locked_track_id(self) -> int | None:
        return self._locked.track_id if self._locked is not None else None

    def push_frame(self, *a, **kw) -> None:
        pass

    def latest_snapshot(self) -> VisionSnapshot:
        self._snap.timestamp = time.monotonic()
        self._snap.locked_target = self._locked
        return self._snap

    def pin_frame(self, frame_id: int) -> bool:
        fid = int(frame_id)
        if fid == int(self._snap.frame_id) and fid not in self._pinned:
            import dataclasses

            self._pinned[fid] = dataclasses.replace(self._snap)
        return fid in self._pinned or fid == int(self._snap.frame_id)

    def stats(self) -> dict:
        return {
            "vision_fps": 45.0,
            "depth_fps": 15.0,
            "perception_latency_ms": 8.0,
            "vram_mb": 0.0,
            "environment_mode": self._env,
            "locked_track_id": self._locked.track_id if self._locked else None,
            "tracking_score": self._locked.tracking_score if self._locked else None,
            "tracking_health": self._locked.health if self._locked else None,
            "hud_phase": self._phase,
        }


class _TinySeedVision(_FakeVision):
    """A fake that confirms a mask only a few pixels wide (the drift case)."""

    def lock_bbox(
        self,
        bbox_norm: tuple[float, float, float, float],
        description: str,
        *,
        point_norm=None,
        bgr_frame=None,
        init_frame_bgr=None,
    ) -> TrackedTarget:
        h, w = self._snap.bgr_frame.shape[:2]
        bw, bh = 3.0 / w, 4.0 / h
        cx, cy = 0.5, 0.5
        box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        target = TrackedTarget(
            track_id=99,
            description=description,
            bbox_norm=box,
            bbox_xyxy=(box[0] * w, box[1] * h, box[2] * w, box[3] * h),
            center_norm=(cx, cy),
            area_frac=(3.0 * 4.0) / float(w * h),
            tracking_score=0.9,
            distance_m=30.0,
            health="healthy",
        )
        self._locked = target
        self._snap.locked_target = target
        return target


class _DummyExecutor:
    def note_supervisor_contact(self) -> None:
        pass


def test_draw_coord_grid_and_snapshot_do_not_mutate_raw_frame() -> None:
    raw = np.zeros((120, 160, 3), dtype=np.uint8)
    jpeg = render_target_snapshot_jpeg(raw, None, phase="idle", coord_grid=True)
    assert len(jpeg) > 200
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == raw.shape
    assert int(raw.sum()) == 0

    drawn = draw_coord_grid(raw.copy())
    assert int(drawn.sum()) > 0
    assert int(raw.sum()) == 0

    hd = np.zeros((480, 640, 3), dtype=np.uint8)
    drawn_hd = draw_coord_grid(hd.copy())
    assert drawn_hd.shape == (480, 640, 3)
    # The grid lines and edge ticks are on the image itself; no border is added, so the
    # returned image stays the exact coordinate frame.
    assert int(drawn_hd[:24, :, :].sum()) > 0
    assert int(drawn_hd[-24:, :, :].sum()) > 0
    assert int(drawn_hd[:, :24, :].sum()) > 0
    assert int(drawn_hd[:, -24:, :].sum()) > 0
    # Center (0.5, 0.5) dashed intersection + tick cross is visibly drawn
    assert int(drawn_hd[235:245, 315:325, :].sum()) > 0


def test_snapshot_image_is_the_clean_coordinate_frame() -> None:
    raw = np.full((120, 160, 3), 80, dtype=np.uint8)
    raw[0, 0] = (0, 0, 255)  # unique marker to check that the scene is not shifted
    jpeg = render_target_snapshot_jpeg(raw, None, phase="idle")
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    # No grid, border or padding: the JPEG the agent sees is the coordinate frame.
    assert decoded.shape == raw.shape
    # The marker is still at the top-left, so [0, 1] maps to this exact image.
    assert int(decoded[0:3, 0:3, 2].max()) > int(decoded[0:3, 0:3, 0].max())

    # The optional debug grid must not change the image dimensions either.
    grid_jpeg = render_target_snapshot_jpeg(raw, None, phase="idle", coord_grid=True)
    grid_decoded = cv2.imdecode(np.frombuffer(grid_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert grid_decoded is not None and grid_decoded.shape == raw.shape


def test_guidance_is_world_agnostic() -> None:
    from horus.mcp_server.guidance import (
        autonomy_commander_guidance,
        commander_guidance,
        flight_guide,
        mcp_server_instructions,
    )

    texts = (
        mcp_server_instructions("autonomy"),
        mcp_server_instructions("classic"),
        autonomy_commander_guidance(30.0),
        commander_guidance(30.0),
        flight_guide(),
    )
    for text in texts:
        lowered = text.lower()
        for word in ("forest", "gazebo", "gta", "tent", "campsite", "simulator"):
            assert word not in lowered, f"{word!r} leaked into general agent guidance"


def test_guidance_includes_capture_first_delay_awareness_and_clean_frame() -> None:
    from horus.mcp_server.guidance import autonomy_commander_guidance, commander_guidance

    g_auto = autonomy_commander_guidance(30.0)
    assert "capture_snapshot()" in g_auto
    assert "BEFORE calling `yaw_and_scan`" in g_auto
    assert "wait_for_task" in g_auto
    assert "look(pitch_deg, yaw_deg, speed_deg_s" in g_auto
    assert "no grid, numbers, border or padding" in g_auto
    # The find contract is explicit: lock first, then approach by track id.
    assert "lock_target(point=[x, y]" in g_auto
    assert "approach_target(track_id=<lock.track_id>" in g_auto
    assert "coord_space=\"norm\"" in g_auto
    assert "frame_id" in g_auto

    g_classic = commander_guidance(30.0)
    assert "take real seconds" in g_classic
    assert "inspect your initial frame after `take_off` before turning" in g_classic


def test_normalize_agent_coords_requires_an_explicit_space() -> None:
    # The default is normalized to the exact image; no border offset is applied.
    pt, box = _normalize_agent_coords([0.5, 0.25], [0.2, 0.1, 0.8, 0.9], (480, 640, 3))
    assert pt == (0.5, 0.25)
    assert box == (0.2, 0.1, 0.8, 0.9)

    # 0..1000 and pixels are explicit alternatives, never guessed.
    pt_1000, _, space_1000 = _normalize_agent_coords_ex([800, 500], None, (480, 640, 3), "0_1000")
    assert space_1000 == "0_1000"
    assert pt_1000 == (0.8, 0.5)

    pt_px, _, space_px = _normalize_agent_coords_ex([320, 240], None, (480, 640, 3), "pixels")
    assert space_px == "pixels"
    assert pt_px == (0.5, 0.5)

    # 'auto' was removed because pixel and 0..1000 values overlap on small images.
    with pytest.raises(ValueError, match="ambiguous"):
        _normalize_agent_coords_ex([320, 240], None, (480, 640, 3), "auto")

    # Values outside the chosen range are rejected instead of silently clamped.
    with pytest.raises(ValueError, match="coord_space='norm'"):
        _normalize_agent_coords_ex([800, 500], None, (480, 640, 3), "norm")
    with pytest.raises(ValueError, match="coord_space='pixels'"):
        _normalize_agent_coords_ex([900, 240], None, (480, 640, 3), "pixels")


def test_lock_target_seeds_on_the_requested_frame_and_reports_expiry() -> None:
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]

    res = skills.lock_target(point=[0.5, 0.5], description="person", frame_id=123)
    assert res["status"] == "success"
    assert res["lock"]["seed_frame_id"] == 123
    assert res["lock"]["seed_frame_expired"] is False
    assert res["lock"]["coord_space_used"] == "norm"
    assert vision.frame_lookups[-1] == 123
    assert vision.lock_calls[-1]["used_init_frame"] is True

    expired = skills.lock_target(point=[0.5, 0.5], description="person", frame_id=999)
    assert expired["status"] == "success"
    assert expired["lock"]["seed_frame_expired"] is True
    assert "expired" in (expired["message"] or "").lower()

    # approach_target forwards frame_id to the same seed path (clear first so it re-seeds).
    vision.clear_lock()
    app = skills.approach_target(
        point=[0.5, 0.5], description="person", frame_id=123, stop_distance_m=2.0, timeout_s=4.0
    )
    assert app["status"] == "success"
    assert vision.frame_lookups[-1] == 123
    ctrl.close()


def test_lock_target_rejects_a_few_pixel_seed_and_flies_nothing() -> None:
    vision = _TinySeedVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    gimbal = FakeGimbal(0.0)
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl, gimbal=gimbal)  # type: ignore[arg-type]
    try:
        res = skills.lock_target(point=[0.5, 0.5], description="distant person")
        assert res["status"] == "no_lock"
        assert res["lock"]["seed_too_small"] is True
        assert res["lock"]["seed_box_px"] == [3.0, 4.0]
        assert "too small" in res["message"]
        assert vision.locked_target() is None
        # A rejected seed carries no usable identity and does not aim the gimbal: the
        # inspected frame's points stay valid for a retry on the same frame.
        assert res["lock"]["track_id"] is None
        assert res["lock"]["tracker_state"] == "no_lock"
        assert res["lock"]["active"] is False
        assert gimbal.points == []
        # The seed is 30 m out at frame center on a north-facing hover, so the suggested
        # leg is capped at the 8 m bounded-leg limit, holding altitude.
        hint = res["fly_closer"]
        assert hint["estimated_horizontal_distance_m"] == 30.0
        assert hint["suggested_travel_m"] == 8.0
        assert hint["suggested_goto"] == {"north_m": 8.0, "east_m": 0.0, "up_m": 2.0}
        assert "goto(north_m=8.0" in res["message"]

        # The one-call approach must refuse the same seed instead of flying to pavement.
        res2 = skills.approach_target(
            point=[0.5, 0.5], description="distant person", stop_distance_m=3.0, timeout_s=3.0
        )
        assert res2["status"] == "no_lock"
        assert "too small" in res2["message"]
    finally:
        ctrl.close()


def test_lock_target_and_one_step_approach_under_agent_grounding() -> None:
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    gimbal = FakeGimbal(0.0)
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl, gimbal=gimbal)  # type: ignore[arg-type]

    # 1. Explicit lock_target with point=[0.7, 0.4] slews gimbal and seeds DAM4SAM with 0 cloud calls
    lock_res = skills.lock_target(point=[0.7, 0.4], description="person in red jacket")
    assert lock_res["status"] == "success"
    assert lock_res["cloud_calls"] == 0
    assert lock_res["image_size"] == [320, 240]
    assert lock_res["frame_id"] == 7
    assert len(lock_res["snapshot_jpeg"]) > 200
    assert gimbal.points[-1][1] > 5.0  # yawed right toward x=0.7

    # 2. One-step approach_target(point=[0.5, 0.5]) arrives cleanly at stop_distance_m=2.0 with 0 cloud calls
    app_res = skills.approach_target(
        point=[0.5, 0.5],
        description="person",
        stop_distance_m=2.0,
        timeout_s=4.0,
    )
    assert app_res["status"] == "success"
    assert app_res["cloud_calls"] == 0
    ctrl.close()


def test_agent_mode_locate_and_lock_and_target_lost_handover(monkeypatch) -> None:
    from horus.autonomy import skills as skills_module

    monkeypatch.setattr(skills_module, "OUT_OF_VIEW_TIMEOUT_S", 0.25)
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]

    # locate_and_lock in agent mode returns needs_agent_point with coord-grid snapshot
    loc = skills.locate_and_lock("injured hiker")
    assert loc["status"] == "needs_agent_point"
    assert loc["cloud_calls"] == 0
    assert loc["frame_id"] == 7
    assert len(loc["snapshot_jpeg"]) > 200

    # approach_target with no lock in agent mode returns no_lock with snapshot
    no_lock = skills.approach_target(description="injured hiker")
    assert no_lock["status"] == "no_lock"
    assert len(no_lock["snapshot_jpeg"]) > 200

    # If DAM4SAM goes out_of_view mid-flight during approach, the loop holds still for the
    # out-of-view wait timeout (0 cloud calls), then returns target_lost cleanly.
    skills.lock_target(point=[0.5, 0.5], description="injured hiker")
    # Force the loop path: the fake normally reports 2.0 m, which is now already inside the
    # approach band and would (correctly) return success without flying.
    assert vision._locked is not None
    vision._locked.distance_m = 12.0
    snap_calls = 0
    orig_latest = vision.latest_snapshot

    def _drop_after_first_tick():
        nonlocal snap_calls
        snap_calls += 1
        if snap_calls >= 2 and vision._locked is not None:
            vision._locked.health = "out_of_view"
            vision._locked.tracker_state = "out_of_view"
            vision._locked.visible = False
        return orig_latest()

    vision.latest_snapshot = _drop_after_first_tick  # type: ignore[method-assign]
    lost_res = skills.approach_target(description="injured hiker", stop_distance_m=1.5, timeout_s=6.0)
    assert lost_res["status"] == "target_lost"
    assert lost_res["cloud_calls"] == 0
    assert vision.locked_target() is None
    ctrl.close()


def test_control_mode_manager_and_mcp_tools_expose_agent_vision(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ControlModeManager, "readiness", lambda self: {"ready": True})
    store = StudioSettingsStore(tmp_path)
    st = store.load_settings()
    assert st.autonomy_grounding_provider == "agent"

    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    cmm = ControlModeManager(
        flight,
        settings_store=store,
        vision_factory=lambda **kw: _FakeVision(**kw),  # type: ignore[arg-type]
    )
    assert cmm.grounding_provider_name == "agent"
    res = cmm.switch_mode("autonomy")
    assert res["ok"] is True
    assert isinstance(cmm.grounding, AgentGroundingProvider)

    mcp = create_mcp(
        HorusConfig(),
        _DummyExecutor(),
        flight,
        None,
        control_mode_manager=cmm,
    )

    async def _check() -> None:
        tools = {t.name for t in mcp._tool_manager.list_tools()}
        assert "lock_target" in tools
        assert "lock_target" in AUTONOMY_TOOLS
        ctx = mcp._tool_ctx  # type: ignore[attr-defined]
        snap_blocks = autonomy_tools.capture_snapshot(ctx)
        meta = json.loads(snap_blocks[1].text)
        assert meta["status"] == "success"
        assert meta["image_size"] == [320, 240]
        assert "lock_target" in meta["coord_guide"]
        # Coordinate grid defaults OFF for external spotters unless explicitly requested.
        cmm.set_grounding_provider("moondream")
        no_grid_blocks = autonomy_tools.capture_snapshot(ctx)
        no_grid_meta = json.loads(no_grid_blocks[1].text)
        assert "coord_guide" not in no_grid_meta
        cmm.set_grounding_provider("agent")
        # The agent is told to spot once and hand the point to the flying skill, not to re-lock first.
        assert "approach_target" in meta["next"]

        lock_blocks = await autonomy_tools.lock_target(ctx, point=[0.4, 0.6], description="red crate")
        lock_meta = json.loads(lock_blocks[1].text)
        assert lock_meta["status"] == "success"
        assert lock_meta["lock"]["provider"] == "agent"
        assert lock_meta["cloud_calls"] == 0

        # Grounded warning check: when disarmed on the ground (up_m=0.0, armed=False),
        # capture_snapshot reports airborne=False and prompts take_off + wait_for_task first,
        # and lock_target reminds the agent to take off before approaching.
        flight._telemetry.pose = Pose(0.0, 0.0, 0.0)
        flight._telemetry.armed = False
        ground_blocks = autonomy_tools.capture_snapshot(ctx)
        ground_meta = json.loads(ground_blocks[1].text)
        assert ground_meta["airborne"] is False
        assert "take_off" in ground_meta["next"]
        assert "wait_for_task" in ground_meta["next"]

        ground_lock_blocks = await autonomy_tools.lock_target(ctx, point=[0.5, 0.5], description="rock")
        ground_lock_meta = json.loads(ground_lock_blocks[1].text)
        assert ground_lock_meta["airborne"] is False
        assert "take_off" in ground_lock_meta["message"]

    asyncio.run(_check())
    cmm.close()


def test_no_auto_land_guidance_and_docstrings() -> None:
    from horus.mcp_server import flight as flight_tools
    from horus.mcp_server.guidance import (
        autonomy_commander_guidance,
        commander_guidance,
        mcp_server_instructions,
    )

    for mode in ("autonomy", "classic"):
        instr = mcp_server_instructions(mode)
        assert "DO NOT AUTO-LAND" in instr
        assert "NEVER call `land()` or `rth()`" in instr

    auton = autonomy_commander_guidance(30.0)
    assert "AFTER COMPLETING A TASK" in auton
    assert "NEVER call `land()` or `rth()` automatically" in auton

    classic = commander_guidance(30.0)
    assert "AFTER COMPLETING A TASK" in classic
    assert "Do NOT call `land()` or `rth()` automatically" in classic

    assert flight_tools.land.__doc__ is not None
    assert "do NOT call" in flight_tools.land.__doc__
    assert "automatically" in flight_tools.land.__doc__

    assert flight_tools.rth.__doc__ is not None
    assert "do NOT" in flight_tools.rth.__doc__
    assert "automatically" in flight_tools.rth.__doc__


def test_measure_distance_single_point_world_projection() -> None:
    vision = _FakeVision(width=640, height=480)
    vision._snap.depth_map_m = np.full((480, 640), 10.0, dtype=np.float32)
    vision._snap.capture_heading_deg = 90.0  # facing East
    vision._snap.capture_gimbal_pitch_deg = -30.0
    vision._snap.capture_gimbal_yaw_deg = 0.0

    flight = FakeFlight(Pose(north_m=2.0, east_m=5.0, up_m=8.0), armed=True, mode="GUIDED")
    flight._telemetry.heading_deg = 90.0
    gimbal = FakeGimbal(pitch_deg=-30.0)
    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl, gimbal=gimbal, hfov_deg=90.0)  # type: ignore[arg-type]

    res = skills.measure_distance(point=[0.5, 0.5], include_image=True)
    assert res["status"] == "success"
    assert len(res["snapshot_jpeg"]) > 200
    assert len(res["measurements"]) == 1

    m = res["measurements"][0]
    assert m["distance_m"] == 10.0
    assert m["optical_depth_m"] == 10.0
    assert m["bearing_deg"] == 0.0
    assert m["elevation_deg"] == 0.0
    assert m["camera_xyz_m"] == [0.0, 0.0, 10.0]
    # Facing East (heading=90, gimbal_yaw=0), pitched -30 deg down:
    # fwd_horiz = 10 * cos(-30) = 8.66 m East; d_up = 10 * sin(-30) = -5.0 m
    assert abs(m["horizontal_distance_m"] - 8.66) < 0.05
    assert abs(m["vertical_delta_m"] - (-5.0)) < 0.05
    assert abs(m["world_bearing_deg"] - 90.0) < 0.2
    wp = m["world_pose"]
    assert abs(wp["north_m"] - 2.0) < 0.05
    assert abs(wp["east_m"] - 13.66) < 0.05
    assert abs(wp["up_m"] - 3.0) < 0.05
    ctrl.close()


def test_measure_distance_two_points_and_bbox() -> None:
    vision = _FakeVision(width=400, height=400)
    depth = np.full((400, 400), 6.0, dtype=np.float32)
    # Give bbox [0.25, 0.25, 0.75, 0.75] an inner core around 5.0m with outliers on edges
    depth[100:300, 100:300] = 5.0
    depth[100:105, 100:300] = 20.0
    vision._snap.depth_map_m = depth
    vision._snap.capture_heading_deg = 0.0
    vision._snap.capture_gimbal_pitch_deg = 0.0
    vision._snap.capture_gimbal_yaw_deg = 0.0

    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    # hfov=90 deg on square 400x400 image => half_tan = 1.0 => x_cam = z * 2 * (px - 0.5)
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl, hfov_deg=90.0)  # type: ignore[arg-type]

    res = skills.measure_distance(
        point=[0.25, 0.5],
        point_b=[0.75, 0.5],
        bbox=[0.25, 0.25, 0.75, 0.75],
        include_image=False,
    )
    assert res["status"] == "success"
    assert "snapshot_jpeg" not in res
    assert len(res["measurements"]) == 2
    # At depth 5.0m (inside 100..300) and px=0.25 / 0.75: x_cam = -2.5m and +2.5m => span = 5.0m
    between = res["between_points"]
    assert between["from"] == "A"
    assert between["to"] == "B"
    assert abs(between["distance_3d_m"] - 5.0) < 0.05
    assert abs(between["horizontal_distance_m"] - 5.0) < 0.05
    assert abs(between["vertical_delta_m"]) < 0.05

    bm = res["bbox_measurement"]
    assert bm["optical_depth_m"] == 5.0
    assert bm["min_m"] == 5.0
    assert bm["max_m"] == 5.0

    batch_res = skills.measure_distance(
        points=[[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]],
        include_image=False,
    )
    assert [m["label"] for m in batch_res["measurements"]] == ["P1", "P2", "P3"]
    assert "between_points" not in batch_res
    ctrl.close()


def test_zoom_frame_magnifies_and_maps_back_to_the_original_frame() -> None:
    vision = _FakeVision(width=400, height=400)
    vision._snap.depth_map_m = np.full((400, 400), 5.0, dtype=np.float32)
    vision._snap.capture_heading_deg = 0.0
    vision._snap.capture_gimbal_pitch_deg = 0.0
    vision._snap.capture_gimbal_yaw_deg = 0.0

    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl, hfov_deg=90.0)  # type: ignore[arg-type]

    res = skills.zoom_frame(point=[0.4, 0.6], zoom=4.0)
    assert res["status"] == "success"
    assert res["zoom"] == 4.0
    assert res["frame_id"] == 7
    assert res["lock_point"] == [0.4, 0.6]
    assert res["crop_center"] == [0.4, 0.6]
    assert res["crop_norm"] == [0.275, 0.475, 0.525, 0.725]
    assert res["distance_m"] == 5.0
    assert isinstance(res["world_pose"], dict)
    assert "frame_id=7" in res["next"]
    assert res.get("snapshot_jpeg")
    assert res["requested_zoom"] == 4.0 and "zoom_clamped" not in res

    # The zoom is capped at 8x; say so instead of silently returning a different magnification.
    maxed = skills.zoom_frame(point=[0.5, 0.5], zoom=20.0, include_image=False)
    assert maxed["zoom"] == 8.0
    assert "limited to the maximum 8" in maxed["zoom_clamped"]

    # At a frame edge the crop slides inward but lock_point stays the requested target.
    edge = skills.zoom_frame(point=[0.02, 0.5], zoom=4.0, include_image=False)
    assert edge["lock_point"] == [0.02, 0.5]
    assert edge["crop_center"] == [0.125, 0.5]
    assert edge["crop_norm"][0] == 0.0

    bbox_res = skills.zoom_frame(bbox=[0.42, 0.55, 0.48, 0.65], zoom=4.0)
    assert bbox_res["status"] == "success"
    assert bbox_res["crop_norm"][0] <= 0.42 and bbox_res["crop_norm"][2] >= 0.48
    assert bbox_res["crop_norm"][1] <= 0.55 and bbox_res["crop_norm"][3] >= 0.65

    no_image = skills.zoom_frame(point=[0.4, 0.6], include_image=False)
    assert "snapshot_jpeg" not in no_image
    ctrl.close()


def test_measure_distance_mcp_tool_and_fallbacks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ControlModeManager, "readiness", lambda self: {"ready": True})
    assert "measure_distance" in AUTONOMY_TOOLS
    assert "zoom_frame" in AUTONOMY_TOOLS
    store = StudioSettingsStore(tmp_path)
    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    cmm = ControlModeManager(
        flight,
        settings_store=store,
        vision_factory=lambda **kw: _FakeVision(**kw),  # type: ignore[arg-type]
    )
    assert cmm.switch_mode("autonomy")["ok"] is True

    mcp = create_mcp(
        HorusConfig(),
        _DummyExecutor(),
        flight,
        None,
        control_mode_manager=cmm,
    )

    async def _check() -> None:
        tools = {t.name for t in mcp._tool_manager.list_tools()}
        assert "measure_distance" in tools
        ctx = mcp._tool_ctx  # type: ignore[attr-defined]

        # Bare call defaults to measuring center (0.5, 0.5)
        blocks = await autonomy_tools.measure_distance(ctx)
        assert len(blocks) == 2
        meta = json.loads(blocks[1].text)
        assert meta["status"] == "success"
        assert meta["measurements"][0]["label"] == "center"
        assert meta["measurements"][0]["distance_m"] == 4.0

        # include_image=False omits JPEG block
        blocks_no_img = await autonomy_tools.measure_distance(ctx, point=[0.5, 0.5], include_image=False)
        assert len(blocks_no_img) == 1
        meta_no_img = json.loads(blocks_no_img[0].text)
        assert meta_no_img["status"] == "success"

        # A never-retained frame is refused instead of measuring the live frame silently.
        stale = await autonomy_tools.measure_distance(ctx, point=[0.5, 0.5], frame_id=6)
        stale_meta = json.loads(stale[0].text)
        assert stale_meta["status"] == "stale_frame"
        assert stale_meta["requested_frame_id"] == 6 and stale_meta["current_frame_id"] == 7
        fresh = await autonomy_tools.measure_distance(
            ctx, point=[0.5, 0.5], frame_id=7, include_image=False
        )
        assert json.loads(fresh[0].text)["status"] == "success"

        # The streaming case from the 2026-12-05 flight: the camera has advanced past the
        # inspected frame (frame 7 pinned by the calls above, live frame now 8), and
        # measure_distance must still measure the pinned inspected frame, not refuse it
        # for not being the live frame.
        cmm.vision.pin_frame(7)
        cmm.vision._snap.frame_id = 8
        pinned = await autonomy_tools.measure_distance(
            ctx, point=[0.5, 0.5], frame_id=7, include_image=False
        )
        pinned_meta = json.loads(pinned[0].text)
        assert pinned_meta["status"] == "success"
        assert pinned_meta["frame_id"] == 7
        assert pinned_meta["measurements"][0]["distance_m"] == 4.0

        # zoom_frame returns the same frame magnified and maps the crop back to the original.
        assert "zoom_frame" in tools
        zoom_blocks = await autonomy_tools.zoom_frame(ctx, point=[0.5, 0.5], zoom=4.0)
        assert len(zoom_blocks) == 2
        zoom_meta = json.loads(zoom_blocks[1].text)
        assert zoom_meta["status"] == "success"
        assert zoom_meta["zoom"] == 4.0
        assert zoom_meta["lock_point"] == [0.5, 0.5]
        assert zoom_meta["crop_norm"] == [0.375, 0.375, 0.625, 0.625]
        zoom_no_img = await autonomy_tools.zoom_frame(ctx, point=[0.5, 0.5], include_image=False)
        assert len(zoom_no_img) == 1
        zoom_stale = await autonomy_tools.zoom_frame(ctx, point=[0.5, 0.5], frame_id=999)
        assert json.loads(zoom_stale[0].text)["status"] == "stale_frame"

        # depth_map_m=None returns depth_unavailable cleanly
        cmm.vision._snap.depth_map_m = None  # type: ignore[union-attr]
        unavail_blocks = await autonomy_tools.measure_distance(ctx, point=[0.5, 0.5])
        unavail_meta = json.loads(unavail_blocks[0].text)
        assert unavail_meta["status"] == "depth_unavailable"
        assert unavail_meta["error_kind"] == "depth_unavailable"

    asyncio.run(_check())
    cmm.close()


def test_approach_target_returns_immediately_when_the_lock_is_already_in_the_stop_band() -> None:
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        lock = skills.lock_target(point=[0.5, 0.5], description="person")
        assert lock["status"] == "success"

        # _FakeVision reports 2.0 m, so stop=2.0 / max=2.45 is already satisfied. The skill must
        # report success without flying another leg (and must not back away to "reach" the stop).
        res = skills.approach_target(
            track_id=lock["lock"]["track_id"],
            stop_distance_m=2.0,
            max_distance_m=2.45,
            timeout_s=1.0,
        )

        assert res["status"] == "success"
        assert res["already_in_range"] is True
        assert res["traveled_m"] == 0.0
        assert res["lock"]["distance_m"] == 2.0
        assert "Do NOT fly a new search leg" in res["next"]
        assert res["lock"]["world_pose"] is not None
        # Confirmation geometry is structured data, not only numbers inside the next text.
        assert res["lock"]["bbox_norm"] == lock["lock"]["bbox_norm"]
    finally:
        ctrl.close()


def test_current_heading_uses_telemetry_heading_not_a_missing_pose_yaw() -> None:
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    flight._telemetry.heading_deg = 123.4
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        # Pose only carries north/east/up, so the old pose.yaw_deg lookup always returned 0.
        assert skills._current_heading_deg() == pytest.approx(123.4)
    finally:
        ctrl.close()


def test_look_around_labels_views_with_the_real_telemetry_heading(monkeypatch) -> None:
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    flight._telemetry.heading_deg = 90.0
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        # Skip the real 90-degree physical turns; we only care about the reported headings.
        monkeypatch.setattr(skills, "_yaw_step", lambda cancel, step: None)
        res = skills.look_around(num_views=4, pitch_deg=-20.0)
        assert res["status"] == "success"
        assert [v["heading_deg"] for v in res["views"]] == [90.0, 180.0, 270.0, 0.0]
        assert [v["relative_deg"] for v in res["views"]] == [0.0, 90.0, 180.0, 270.0]
        assert res["views"][0]["tile_origin_px"] == [0, 0]
        assert res["views"][3]["tile_origin_px"] == [640, 480]
    finally:
        ctrl.close()


def test_certainty_is_the_gate_not_distance_or_a_tight_bbox() -> None:
    """A far point lock is legitimate (DAM4SAM tracks it, approach closes the range); the
    gate is being sure of the sighting. No agent-facing text may sell a tight bbox as the
    fix for an uncertain or merged sighting."""
    from horus.autonomy.skills import COORD_GUIDE_TEXT, ZOOM_COORD_GUIDE_TEXT
    from horus.mcp_server.guidance import (
        autonomy_commander_guidance,
        flight_guide,
        mcp_server_instructions,
    )

    texts = (
        COORD_GUIDE_TEXT,
        ZOOM_COORD_GUIDE_TEXT,
        mcp_server_instructions("autonomy"),
        autonomy_commander_guidance(30.0),
        flight_guide(),
    )
    for text in texts:
        assert "prefer a tight bbox" not in text.lower()
        lowered = text.lower()
        assert "sure" in lowered or "certain" in lowered
    assert "approximate" in COORD_GUIDE_TEXT
    assert "approach_target" in COORD_GUIDE_TEXT
    assert "do not lock" in ZOOM_COORD_GUIDE_TEXT.lower()


def test_lock_target_success_warns_not_to_approach_a_merged_box() -> None:
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        orig_lock = vision.lock_target

        def _merged(description, **kwargs):  # mask swallowed a neighbouring structure
            target = orig_lock(description, **kwargs)
            target.area_frac = 0.5
            return target

        vision.lock_target = _merged  # type: ignore[method-assign]
        res = skills.lock_target(point=[0.5, 0.5], description="man by the table")
        assert res["status"] == "success"
        assert res["lock"]["seed_warning"] is not None
        assert "ONLY" in res["message"]
        assert "do NOT approach on this lock" in res["message"]
    finally:
        ctrl.close()


def _forward_ratio_vision(ratio: float):
    """Fake vision whose lock returns a forward-propagated seed with a given area ratio."""
    vision = _FakeVision()
    orig_lock = vision.lock_target

    def _forward(description, **kwargs):
        target = orig_lock(description, **kwargs)
        target.seed_source = "forward"
        target.seed_area_ratio = ratio
        return target

    vision.lock_target = _forward  # type: ignore[method-assign]
    return vision


def test_lock_target_rejects_a_forward_seed_whose_mask_exploded_between_frames() -> None:
    """Seeding from an older frame taken facing elsewhere must not return a confident
    wrong-object lock: a mask that grows 13x between the inspected frame and the live
    frame is on a different object in the live picture, so lock_target must say
    no_lock (null track, lock cleared) instead of success."""
    vision = _forward_ratio_vision(13.0)
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        res = skills.lock_target(point=[0.5, 0.5], description="person wearing red", frame_id=6)
        assert res["status"] == "no_lock"
        assert res["lock"]["track_id"] is None
        assert res["lock"]["active"] is False
        assert res["lock"]["seed_suspect_forward"] is True
        assert "Nothing was locked" in res["message"]
        assert "capture_snapshot" in res["message"]
        assert vision.locked_target() is None
        # The returned picture is the live frame, and the result says so.
        assert res["seed_frame_id"] == 6
        assert res["live_frame_id"] == 7
        assert res["returned_image_is_seed_frame"] is False
    finally:
        ctrl.close()


def test_lock_target_keeps_a_moderate_forward_seed() -> None:
    """A forward seed whose mask area barely changed (camera essentially still) is a
    normal lock and must still succeed."""
    vision = _forward_ratio_vision(1.8)
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        res = skills.lock_target(point=[0.5, 0.5], description="person", frame_id=6)
        assert res["status"] == "success"
        assert res["lock"]["seed_suspect_forward"] is False
        assert res["lock"]["track_id"] is not None
        assert res["returned_image_is_seed_frame"] is False
        assert "LIVE frame" in res["message"]
    finally:
        ctrl.close()


def test_look_around_reports_end_heading_and_drift(monkeypatch) -> None:
    """The panorama must report where the nose ended up: a yaw step that under-rotates
    by 17 degrees on every step must show up as heading_drift_deg, not silently leave
    the agent believing it still faces its start heading."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    flight._telemetry.heading_deg = 90.0
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        def _under_rotating_yaw_step(cancel, step):
            flight._telemetry.heading_deg = (flight._telemetry.heading_deg + step - 17.0) % 360.0
            return None

        monkeypatch.setattr(skills, "_yaw_step", _under_rotating_yaw_step)
        res = skills.look_around(num_views=4, pitch_deg=-20.0)
        assert res["status"] == "success"
        assert res["start_heading_deg"] == 90.0
        assert res["end_heading_deg"] == pytest.approx(73.0)
        assert res["heading_drift_deg"] == pytest.approx(-17.0)
        assert "heading_drift_deg=-17.0" in res["next"]
    finally:
        ctrl.close()


def test_look_around_emits_view_captured_at_each_snapshot(monkeypatch) -> None:
    """Each view in the sweep announces its actual capture moment, so the
    control app can play the capture animation in sync instead of guessing."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    emitted: list[tuple[str, str, dict]] = []
    skills = AutonomySkills(
        vision,
        AgentGroundingProvider(),
        ctrl,
        event_callback=lambda kind, summary, data: emitted.append((kind, summary, dict(data))),
    )  # type: ignore[arg-type]
    try:
        monkeypatch.setattr(skills, "_yaw_step", lambda cancel, step: None)
        res = skills.look_around(num_views=4, pitch_deg=-20.0)
        assert res["status"] == "success"
        captured = [data for kind, _summary, data in emitted if kind == "view_captured"]
        assert [d["view_index"] for d in captured] == [1, 2, 3, 4]
        assert all(d["num_views"] == 4 and d["frame_id"] == 7 and d["tool"] == "look_around" for d in captured)
    finally:
        ctrl.close()


def test_yaw_step_turns_closed_loop_on_heading() -> None:
    """_yaw_step must steer on measured heading, not timed open-loop rate: with a
    vehicle that only achieves 75% of the commanded yaw rate, the closed loop still
    lands on the target heading (the timed version under-rotated by a quarter)."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        state = {"hdg": 10.0}

        class _StubProfile:
            max_yaw_rate_deg_s = 30.0

        class _StubController:
            profile = _StubProfile()
            pilot_override_triggered = False

            def begin_streaming(self, require_perception=False):
                pass

            def set_command(self, _vx, _vy, _vz, yaw_rate):
                state["hdg"] = (state["hdg"] + 0.75 * float(yaw_rate) * 0.04) % 360.0

            def stop_and_hover(self):
                pass

        skills.controller = _StubController()  # type: ignore[assignment]
        skills._current_heading_deg = lambda: state["hdg"]  # type: ignore[method-assign]
        err = skills._yaw_step(threading.Event(), 36.0)
        assert err is None
        landed = abs((state["hdg"] - 46.0 + 180.0) % 360.0 - 180.0)
        assert landed <= 3.0
    finally:
        ctrl.close()


def test_zoom_frame_reports_actual_zoom_for_a_small_bbox() -> None:
    """A bbox smaller than the requested crop returns a larger magnification; say so
    in zoom_note instead of leaving requested_zoom and zoom disagreeing silently."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        res = skills.zoom_frame(bbox=[0.42, 0.55, 0.48, 0.65], zoom=4.0, include_image=False)
        assert res["status"] == "success"
        assert res["requested_zoom"] == 4.0
        assert res["zoom"] > 4.0
        assert "minimum crop" in res["zoom_note"]
    finally:
        ctrl.close()


def test_guidance_warns_about_live_picture_locks_panorama_tiles_and_world_pose_goto() -> None:
    from horus.mcp_server.guidance import (
        autonomy_commander_guidance,
        flight_guide,
        mcp_server_instructions,
    )

    texts = (
        mcp_server_instructions("autonomy"),
        autonomy_commander_guidance(30.0),
        flight_guide(),
    )
    for text in texts:
        lowered = text.lower()
        assert "clear_target_lock" in lowered
        assert "never goto" in lowered and "world_pose" in lowered
        assert "heading_deg=<that view's heading_deg>" in text
        assert "backs away into the stop band" in lowered
        assert "slant_distance_m" in text
        assert "include_coord_guide=true" in lowered
        assert "tile pictures follow" in lowered
        # Lessons for flying agents live in these served texts (and tool results),
        # never only in repo-internal docs a flying agent outside the repo cannot see.
        assert "vehicle_pose" in lowered
        assert "stale_frame only means" in lowered
        assert "turns the camera" in lowered


def test_coord_guide_is_sent_once_per_session_then_omitted_with_a_note() -> None:
    """The ~900-char coordinate guide must not repeat on every picture result: first
    send carries it, later sends carry a short omitted-note, reset brings it back."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        first = skills.zoom_frame(point=[0.5, 0.5], zoom=4.0, include_image=False)
        assert "lock_point" in first["coord_guide"]
        second = skills.zoom_frame(point=[0.5, 0.5], zoom=4.0, include_image=False)
        assert "coord_guide" not in second
        assert second["coord_guide_omitted"] is True
        assert "include_coord_guide=True" in second["coord_guide_note"]
        skills.reset_coord_guides()
        third = skills.zoom_frame(point=[0.5, 0.5], zoom=4.0, include_image=False)
        assert "lock_point" in third["coord_guide"]

        lock_first = skills.lock_target(point=[0.5, 0.5], description="person")
        assert lock_first["status"] == "success"
        assert "coord_space" in lock_first["coord_guide"]
        lock_second = skills.lock_target(point=[0.5, 0.5], description="person")
        assert lock_second["status"] == "success"
        assert "coord_guide" not in lock_second
        assert lock_second["coord_guide_omitted"] is True
    finally:
        ctrl.close()


def test_capture_snapshot_coord_guide_once_and_force_resend(tmp_path: Path) -> None:
    store = StudioSettingsStore(tmp_path)
    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    cmm = ControlModeManager(
        flight,
        settings_store=store,
        vision_factory=lambda **kw: _FakeVision(**kw),  # type: ignore[arg-type]
    )
    assert cmm.switch_mode("autonomy")["ok"] is True
    try:
        mcp = create_mcp(
            HorusConfig(),
            _DummyExecutor(),
            flight,
            None,
            control_mode_manager=cmm,
        )
        ctx = mcp._tool_ctx  # type: ignore[attr-defined]
        first = json.loads(autonomy_tools.capture_snapshot(ctx)[1].text)
        assert "lock_target" in first["coord_guide"]
        second = json.loads(autonomy_tools.capture_snapshot(ctx)[1].text)
        assert "coord_guide" not in second
        assert second["coord_guide_omitted"] is True
        forced = json.loads(autonomy_tools.capture_snapshot(ctx, include_coord_guide=True)[1].text)
        assert "lock_target" in forced["coord_guide"]
    finally:
        cmm.close()


def test_distance_fields_name_their_meaning() -> None:
    """distance_m stays as a compatibility alias, but every result also names what
    the number is: slant for locks/measures, inspected-point depth for zoom."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        zoomed = skills.zoom_frame(point=[0.5, 0.5], zoom=4.0, include_image=False)
        assert zoomed["depth_at_inspected_point_m"] == zoomed["distance_m"]
        assert zoomed["inspected_point_slant_distance_m"] is not None
        assert "optical depth at" in zoomed["distance_m_meaning"]

        measured = skills.measure_distance(point=[0.5, 0.5])
        entry = measured["measurements"][0]
        assert entry["slant_distance_m"] == entry["distance_m"]
        assert "optical_depth_m" in entry
        assert "slant" in measured["distance_m_meaning"]

        locked = skills.lock_target(point=[0.5, 0.5], description="person")
        assert locked["status"] == "success"
        assert locked["lock"]["slant_distance_m"] == locked["lock"]["distance_m"]
        assert locked["lock"]["horizontal_distance_m"] is not None
        assert "slant" in locked["lock"]["distance_m_meaning"]
    finally:
        ctrl.close()


def test_look_around_returns_each_tile_as_its_own_picture(monkeypatch) -> None:
    """Tile pictures follow the panorama in views[] order so points can be read in a
    single tile picture; the MCP formatter emits them as image blocks and keeps the
    JSON text free of binary payloads."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    flight._telemetry.heading_deg = 90.0
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl)  # type: ignore[arg-type]
    try:
        monkeypatch.setattr(skills, "_yaw_step", lambda cancel, step: None)
        res = skills.look_around(num_views=4, pitch_deg=-20.0)
        assert res["status"] == "success"
        assert res["tile_image_count"] == 4
        assert len(res["tile_jpegs"]) == 4
        assert all(isinstance(t, (bytes, bytearray)) and len(t) > 0 for t in res["tile_jpegs"])

        blocks = autonomy_tools._format_skill_result(res)
        # FastMCP Image blocks carry no `.type`; they expose to_image_content().
        images = [b for b in blocks if hasattr(b, "to_image_content")]
        assert len(images) == 5  # panorama + 4 tiles
        payload = json.loads(blocks[-1].text)
        assert "tile_jpegs" not in payload
        assert payload["tile_image_count"] == 4

        bare = skills.look_around(num_views=4, pitch_deg=-20.0, include_tiles=False)
        assert "tile_jpegs" not in bare
    finally:
        ctrl.close()


def test_gimbal_lock_follows_until_released_and_survives_manual_move_stops() -> None:
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    gimbal = FakeGimbal(0.0)
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl, gimbal=gimbal)  # type: ignore[arg-type]
    try:
        refused = skills.set_gimbal_lock(True)
        assert refused["status"] == "no_lock"
        assert skills.gimbal_lock_enabled() is False

        assert skills.lock_target(point=[0.6, 0.5], description="person")["status"] == "success"
        gimbal.points.clear()
        assert vision._locked is not None
        vision._locked.center_norm = (0.85, 0.5)  # as if the drone moved by hand

        on = skills.set_gimbal_lock(True)
        assert on["status"] == "success" and on["gimbal_lock"] is True
        for _ in range(60):
            if gimbal.points and gimbal.points[-1][1] > 5.0:
                break
            time.sleep(0.02)
        assert gimbal.points and gimbal.points[-1][1] > 5.0  # camera slewed onto the target

        # A manual move stops the flying skill (clear_lock=False) but must not release aim.
        skills.stop_and_hover()
        assert skills.gimbal_lock_enabled() is True

        # An emergency-style stop (clear_lock=True) drops target + gimbal lock together.
        skills.stop_and_hover(clear_lock=True)
        assert skills.gimbal_lock_enabled() is False

        assert skills.lock_target(point=[0.6, 0.5], description="person")["status"] == "success"
        assert skills.set_gimbal_lock(True)["status"] == "success"
        skills.clear_target_lock()
        assert skills.gimbal_lock_enabled() is False

        # Explicit release keeps the DAM4SAM target lock itself.
        assert skills.lock_target(point=[0.6, 0.5], description="person")["status"] == "success"
        assert skills.set_gimbal_lock(True)["status"] == "success"
        off = skills.set_gimbal_lock(False)
        assert off["status"] == "cleared" and off["gimbal_lock"] is False
        assert vision.locked_target() is not None
    finally:
        skills.set_gimbal_lock(False)
        ctrl.close()


def test_gimbal_lock_servo_ramps_instead_of_stepping_per_frame() -> None:
    """A target that jumps across the frame must move the camera like a real gimbal servo:
    ramping velocity, braking into the aim point - never an instant step to the new centre."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    gimbal = FakeGimbal(0.0)
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl, gimbal=gimbal)  # type: ignore[arg-type]
    try:
        assert skills.lock_target(point=[0.5, 0.5], description="person")["status"] == "success"
        assert vision._locked is not None
        vision._locked.center_norm = (0.9, 0.5)  # target suddenly far right in frame
        skills._reset_gimbal_lock_servo()
        gimbal.points.clear()
        for frame_id in range(2, 82):
            vision._snap.frame_id = frame_id
            skills._gimbal_lock_step(vision._locked, vision._snap)
        yaws = [p[1] for p in gimbal.points]
        assert yaws, "governor should command a ramping move toward the target"
        assert yaws[0] < 1.0  # first command is a ramp start, not a jump to the aim point
        assert all(b >= a for a, b in zip(yaws, yaws[1:]))  # monotonic approach, no overshoot
        assert yaws[-1] > 2.0  # and it does converge toward the target bearing
    finally:
        ctrl.close()


def test_gimbal_lock_anchor_tracks_translation_smoothly() -> None:
    """With the target fixed in the world and the drone sidestepping, the anchored follower
    slews the camera continuously (line of sight to the anchor point) instead of holding a
    stale world bearing and snapping back on the next frame."""
    vision = _FakeVision()
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    gimbal = FakeGimbal(0.0)
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    skills = AutonomySkills(vision, AgentGroundingProvider(), ctrl, gimbal=gimbal)  # type: ignore[arg-type]
    try:
        assert skills.lock_target(point=[0.5, 0.5], description="person")["status"] == "success"
        assert vision._locked is not None
        skills._reset_gimbal_lock_servo()
        # Anchor the target straight ahead at the fused distance (2 m in the fake).
        vision._snap.frame_id = 2
        skills._gimbal_lock_step(vision._locked, vision._snap)
        assert skills._gl_anchor_pos is not None
        assert skills._gl_anchor_pos[0] == pytest.approx(2.0, abs=0.6)
        gimbal.points.clear()
        # Sidestep the drone 1 m east in small increments while stepping the follower; the
        # camera must yaw left gradually toward the (now left-ahead) anchor, never stepping.
        for i in range(1, 81):
            flight._telemetry.pose = Pose(0.0, i / 80.0, 2.0)
            vision._snap.frame_id = 2 + i
            skills._gimbal_lock_step(vision._locked, vision._snap)
        yaws = [p[1] for p in gimbal.points]
        assert yaws
        assert yaws[0] > -1.0  # ramp start, not a jump to the sidestepped bearing
        assert all(b <= a + 1e-9 for a, b in zip(yaws, yaws[1:]))  # monotonic left slewing
        assert yaws[-1] < -3.0  # converged toward the anchor's new bearing
    finally:
        ctrl.close()


def test_control_mode_manager_gimbal_lock_status(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from horus.mcp_server.server import _apply_live_settings

    store = StudioSettingsStore(tmp_path)
    flight = FakeFlight(Pose(0.0, 0.0, 2.0))
    cmm = ControlModeManager(
        flight,
        settings_store=store,
        vision_factory=lambda **kw: _FakeVision(**kw),  # type: ignore[arg-type]
    )
    try:
        assert cmm.switch_mode("autonomy")["ok"] is True
        ctx = SimpleNamespace(control_mode_manager=cmm)
        refused = _apply_live_settings(ctx, {"_action": "set_gimbal_lock", "enabled": True})
        assert refused["status"] == "no_lock"
        assert cmm.status()["gimbal_lock"] is False

        assert cmm.skills.lock_target(point=[0.5, 0.5], description="person")["status"] == "success"
        on = _apply_live_settings(ctx, {"_action": "set_gimbal_lock", "enabled": True})
        assert on["status"] == "success" and on["gimbal_lock"] is True
        assert cmm.status()["gimbal_lock"] is True
        assert cmm.set_gimbal_lock(False)["gimbal_lock"] is False
        assert cmm.status()["gimbal_lock"] is False
    finally:
        cmm.close()
