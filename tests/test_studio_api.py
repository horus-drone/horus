from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
import time

import httpx
import pytest

from horus.commander.server import create_app
from horus.studio.benchmarks import BenchJob
from horus.studio.link_shaper import LinkShaper
from horus.studio.proc import ProcessGroup
from horus.studio.settings import StudioSettingsStore
from horus.studio.supervisor import StudioSupervisor


class _FakeCommander:
    event_callback = None

    async def submit_task(self, text: str) -> str:
        return f"handled: {text}"

    async def emergency(self, action: str, session=None) -> str:
        return f"emergency:{action}"

    async def reset(self) -> None:
        return None

    async def rebind(self, *args, **kwargs) -> None:
        return None

    async def unbind(self) -> None:
        return None


class _FakeDisplay:
    def __init__(self) -> None:
        self.bound = None

    async def rebind(self, url: str, token: str) -> None:
        self.bound = (url, token)

    async def unbind(self) -> None:
        self.bound = None

    async def state(self):
        return {
            "vehicle": {
                "observation_age_s": 0.1,
                "pose": {"north_m": 0.0, "east_m": 0.0, "up_m": 1.2},
                "battery_remaining_pct": 98,
                "ground_distance": {"distance_m": 1.2},
                "proximity": {"front_m": 3.5},
                "pilot_override": False,
            },
            "perception": {"camera": "streaming"},
        }


class _FakeMcpResult:
    def __init__(self, payload: str) -> None:
        from types import SimpleNamespace

        self.isError = False
        self.content = [SimpleNamespace(type="text", text=payload)]


class _FakeOpener:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    @asynccontextmanager
    async def __call__(self, url: str, token: str):
        opener = self

        class _Sess:
            async def call_tool(self, name: str, args=None):
                opener.calls.append((name, dict(args or {})))
                if name == "operator_command":
                    return _FakeMcpResult('{"task_id": "manual-task", "status": "queued"}')
                return _FakeMcpResult('{"ok": true}')

        yield _Sess()


def test_studio_spectator_view_proxies_for_live_session_and_bench(tmp_path: Path) -> None:
    async def run() -> None:
        seen = []

        def upstream(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.method == "GET":
                return httpx.Response(200, content=b"--horusframe\r\n")
            if request.url.params["view"] == "bad id":
                return httpx.Response(400)
            return httpx.Response(200, json={"heading_deg": 225.0})

        commander = _FakeCommander()
        studio = StudioSupervisor(settings_store=StudioSettingsStore(tmp_path), runs_root=tmp_path)
        studio._state.spectator_url = "http://world:1234/frame.jpg"
        studio.bench._job = BenchJob(
            "job", "builtin", "scripted", tmp_path, 1, tmp_path / "job.log",
            spectator={"url": "http://bench-world:3456/stream.mjpg"},
        )
        await studio._http_client.aclose()
        studio._http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        app = create_app(commander, "laptop", phone_token="phone", studio=studio)
        live = "/api/studio/spectator-view"
        bench = "/api/studio/bench/spectator-view"
        phone = {"Authorization": "Bearer phone"}
        laptop = {"Authorization": "Bearer laptop"}
        payload = {"preset": "free", "azimuth_deg": 45, "elevation_deg": 30, "distance_m": 6, "show_tof": False}
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                assert (await client.post(live + "?view=v1", json=payload)).status_code == 401
                assert (await client.post(bench + "?view=v1", json=payload, headers=phone)).status_code == 403
                assert (await client.post(live, json=payload, headers=phone)).status_code == 400
                assert not seen
                for path, view, headers in ((live, "v1", phone), (bench, "v2", laptop)):
                    response = await client.post(path + f"?view={view}", json=payload, headers=headers)
                    assert response.status_code == 200
                    assert response.json() == {"heading_deg": 225.0}
                assert (await client.post(live + "?view=bad+id", json=payload, headers=phone)).status_code == 400
                response = await client.get("/api/studio/spectator-stream?view=v1&fps=20", headers=phone)
                assert response.content == b"--horusframe\r\n"
                assert [(request.url.host, request.url.path, request.url.params["view"]) for request in seen] == [
                    ("world", "/view", "v1"),
                    ("bench-world", "/view", "v2"),
                    ("world", "/view", "bad id"),
                    ("world", "/stream.mjpg", "v1"),
                ]
                assert all(json.loads(request.content) == payload for request in seen[:3])
                assert seen[-1].url.params["fps"] == "20"
                studio.bench._job.status = "done"
                assert (await client.post(bench + "?view=v2", json=payload, headers=laptop)).status_code == 503
        finally:
            await studio.close()

    asyncio.run(run())


def test_studio_spectator_disconnect_cancels_blocked_upstream_read(tmp_path: Path) -> None:
    async def run() -> None:
        reading = asyncio.Event()
        closed = asyncio.Event()

        class StalledStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                reading.set()
                await asyncio.Future()
                yield b"unexpected chunk"

            async def aclose(self):
                closed.set()

        studio = StudioSupervisor(settings_store=StudioSettingsStore(tmp_path), runs_root=tmp_path)
        studio._state.spectator_url = "http://world:1234/frame.jpg"
        await studio._http_client.aclose()
        studio._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=StalledStream())),
        )
        app = create_app(_FakeCommander(), "laptop", studio=studio)
        scope = {
            "type": "http", "method": "GET", "path": "/api/studio/spectator-stream",
            "headers": [(b"authorization", b"Bearer laptop")],
        }

        async def receive():
            await reading.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            assert message["type"] == "http.response.start"

        try:
            await asyncio.wait_for(app(scope, receive, send), timeout=1)
            assert closed.is_set()
        finally:
            await studio.close()

    asyncio.run(run())


def test_studio_api_auth_token_scoping_settings_shaper_preflight_and_manual_move(tmp_path: Path, monkeypatch) -> None:
    async def run() -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-studio-secret-9999")
        store = StudioSettingsStore(tmp_path / "cfg")
        shaper = LinkShaper()
        opener = _FakeOpener()
        runs_dir = tmp_path / "runs"
        (runs_dir / "demo").mkdir(parents=True)
        (runs_dir / "demo" / "events.jsonl").write_text('{"kind":"ok"}\n', encoding="utf-8")

        commander = _FakeCommander()
        display = _FakeDisplay()
        supervisor = StudioSupervisor(
            settings_store=store,
            link_shaper=shaper,
            runs_root=runs_dir,
            commander=commander,
            display=display,
            session_opener=opener,
        )
        app = create_app(
            commander,
            "laptop-token-123",
            display=display,
            phone_token="phone-token-456",
            studio=supervisor,
        )

        laptop_headers = {"Authorization": "Bearer laptop-token-123"}
        phone_headers = {"Authorization": "Bearer phone-token-456"}

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Unauthenticated is rejected with 401.
            assert (await client.get("/api/studio/status")).status_code == 401

            # Phone token can read status & preflight, but is forbidden (403) on host-mutating routes.
            assert (await client.get("/api/studio/status", headers=phone_headers)).status_code == 200
            assert (await client.get("/api/studio/preflight", headers=phone_headers)).status_code == 200
            assert (await client.put("/api/studio/settings", headers=phone_headers, json={"theme": "light"})).status_code == 403
            assert (await client.post("/api/studio/link-shaper", headers=phone_headers, json={"link_cut": True})).status_code == 403
            assert (await client.post("/api/studio/session/start", headers=phone_headers, json={"mode": "real_drone"})).status_code == 403

            # Laptop token updates settings & secrets; GET never returns raw secret.
            put_res = await client.put(
                "/api/studio/settings",
                headers=laptop_headers,
                json={"theme": "light", "secrets": {"OPENAI_API_KEY": "sk-updated-12345678"}},
            )
            assert put_res.status_code == 200
            assert "sk-updated-12345678" not in put_res.text
            assert put_res.json()["secrets_configured"]["OPENAI_API_KEY"] is True

            # Fault Lab link-shaper updates runtime state.
            shaper_res = await client.post(
                "/api/studio/link-shaper",
                headers=laptop_headers,
                json={"delay_ms": 500, "jitter_ms": 50, "link_cut": True},
            )
            assert shaper_res.status_code == 200
            assert shaper_res.json() == {"delay_ms": 500, "jitter_ms": 50, "link_cut": True}

            # Start remote real_drone session -> binds display + commander and allows manual_move.
            start_res = await client.post(
                "/api/studio/session/start",
                headers=laptop_headers,
                json={"mode": "real_drone", "submode": "remote", "mcp_url": "http://127.0.0.1:8000/mcp", "mcp_token": "tok"},
            )
            assert start_res.status_code == 200
            assert start_res.json()["lifecycle"] == "running"
            assert display.bound == ("http://127.0.0.1:8000/mcp", "tok")

            move_res = await client.post(
                "/api/studio/manual-move",
                headers=laptop_headers,
                json={"action": "take_off", "params": {"altitude_m": 2.0}},
            )
            assert move_res.status_code == 200
            assert move_res.json() == {"action": "take_off", "result": {"task_id": "manual-task", "status": "queued"}}
            assert opener.calls == [
                ("operator_release", {}),
                ("operator_command", {"action": "take_off", "arguments": {"altitude_m": 2.0}, "ttl_s": None}),
            ]

            preflight_res = await client.get("/api/studio/preflight", headers=laptop_headers)
            assert preflight_res.status_code == 200
            items = {item["id"]: item["status"] for item in preflight_res.json()["items"]}
            assert items["telemetry"] == "pass"
            assert items["battery"] == "pass"
            assert items["rangefinder"] == "pass"
            assert items["camera"] == "pass"

            runs_res = await client.get("/api/studio/runs", headers=laptop_headers)
            assert runs_res.status_code == 200
            assert runs_res.json()["runs"][0]["name"] == "demo/events.jsonl"

            stop_res = await client.post("/api/studio/session/stop", headers=laptop_headers)
            assert stop_res.status_code == 200
            assert stop_res.json()["lifecycle"] == "idle"
            assert display.bound is None

        await supervisor.close()

    asyncio.run(run())


def test_process_group_stops_children_cleanly_with_no_orphans() -> None:
    pg = ProcessGroup()
    proc = pg.spawn("sleeper", [sys.executable, "-c", "import time; time.sleep(60)"])
    assert proc.pid is not None and proc.poll() is None
    pg.close()
    deadline = time.monotonic() + 3.0
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.poll() is not None


def test_perception_streams_without_onnx_models(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    from horus.config import PerceptionSettings
    from horus.perception.factory import create_perception_system
    from horus.perception.types import Frame

    monkeypatch.chdir(tmp_path)
    perception = create_perception_system(
        PerceptionSettings(
            source="sim://127.0.0.1:40000",
            detector_model="none",
            embedding_model="color_histogram",
            grounder_url=None,
        ),
        flight=None,  # type: ignore[arg-type]
    )
    frame = Frame(frame_id=1, timestamp=1.0, image=np.zeros((120, 160, 3), dtype=np.uint8))
    obs = perception.process_frame(frame)
    assert obs.frame_id == 1
    assert obs.candidates == ()
    latest = perception.get_frame()
    assert latest is not None and latest.frame_id == 1


def test_manual_move_unwraps_taskgroup_exception_and_uses_udpin_gimbal(tmp_path: Path) -> None:
    @asynccontextmanager
    async def _failing_opener(url: str, token: str):
        raise ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("gimbal reports no attitude")])
        yield  # pragma: no cover

    async def run() -> None:
        supervisor = StudioSupervisor(
            settings_store=StudioSettingsStore(tmp_path / "cfg"),
            link_shaper=LinkShaper(),
            runs_root=tmp_path / "runs",
            commander=_FakeCommander(),
            display=_FakeDisplay(),
            session_opener=_failing_opener,
        )
        supervisor._state.mcp_url = "http://127.0.0.1:8000/mcp"
        supervisor._active_mcp_token = "tok"
        app = create_app(_FakeCommander(), "laptop-token", display=_FakeDisplay(), studio=supervisor)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            res = await client.post(
                "/api/studio/manual-move",
                headers={"Authorization": "Bearer laptop-token"},
                json={"action": "look", "params": {"pitch_deg": -15, "yaw_deg": 0}},
            )
            assert res.status_code == 503
            err = res.json()["error"]
            assert "gimbal reports no attitude" in err
            assert "unhandled errors in a TaskGroup" not in err

        await supervisor.close()

    asyncio.run(run())


def test_live_settings_apply_to_running_board_and_commander_without_restart(tmp_path: Path) -> None:
    from horus.config import CommanderSettings, ExecutorSettings, HorusConfig
    from horus.executor.core import HorusExecutor
    from horus.mcp_server.context import ToolContext
    from horus.mcp_server.server import BearerTokenASGI, _apply_live_settings
    from horus.perception.factory import _NullDetector
    from horus.perception.frame_buffer import FrameBuffer
    from horus.perception.pipeline import PerceptionSystem
    from horus.perception.tracker import PersistentTracker
    from horus.perception.tracks import TrackerConfig
    from tests.fakes import FakeFlight

    class _FakeYolo:
        model_id = "yolov8n.onnx"

        def detect(self, image):
            return ()

    executor = HorusExecutor(FakeFlight(), ExecutorSettings(), autostart=False)
    perception = PerceptionSystem(
        _FakeYolo(),
        PersistentTracker(TrackerConfig()),
        buffer=FrameBuffer(max_seconds=5.0, max_frames=75),
    )
    ctx = ToolContext(
        mcp=type("FakeMCP", (), {})(),
        config=HorusConfig(),
        executor=executor,
        flight=FakeFlight(),
        perception=perception,
        perception_unavailable_reason=None,
        event_log=None,
        image_publisher=None,
        event_bus=None,
    )
    board_app = BearerTokenASGI(
        lambda s, r, se: None,
        {"main": "board-tok", "planner": "planner-tok"},
        settings_handler=lambda payload: _apply_live_settings(ctx, payload),
    )

    class _LiveCommander(_FakeCommander):
        def __init__(self) -> None:
            self.settings = CommanderSettings()
            self.backend = type("Backend", (), {"settings": self.settings})()

    async def run() -> None:
        cmd = _LiveCommander()
        supervisor = StudioSupervisor(
            settings_store=StudioSettingsStore(tmp_path / "cfg"),
            link_shaper=LinkShaper(),
            runs_root=tmp_path / "runs",
            commander=cmd,
            display=_FakeDisplay(),
        )
        supervisor._http_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=board_app),
            base_url="http://127.0.0.1:8000",
        )
        supervisor._state.lifecycle = "running"
        supervisor._state.mode = "builtin_sim"
        supervisor._state.scene = "indoor_sar"
        supervisor._state.mcp_url = "http://127.0.0.1:8000/mcp"
        supervisor._active_mcp_token = "board-tok"

        app = create_app(cmd, "laptop-token", display=_FakeDisplay(), studio=supervisor)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            res = await client.put(
                "/api/studio/settings",
                headers={"Authorization": "Bearer laptop-token"},
                json={
                    "flight_speed_m_s": 3.5,
                    "executor_control_hz": 20.0,
                    "perception_yolo_enabled": False,
                    "perception_render_width_px": 480,
                    "perception_ring_buffer_s": 9.0,
                    "ai_max_turns": 25,
                },
            )
            assert res.status_code == 200
            data = res.json()
            assert data["live_applied"]["ok"] is True

        # Commander settings updated live
        assert cmd.settings.max_turns == 25
        assert cmd.backend.settings.max_turns == 25
        # Executor settings updated live (indoor_sar speed capped at 2.0)
        assert executor.settings.speed_m_s == 2.0
        assert executor.settings.control_hz == 20.0
        # Perception settings & YOLO toggle updated live
        assert isinstance(perception.detector, _NullDetector)
        assert ctx.config.perception.render_width_px == 480
        assert perception.buffer.max_seconds == 9.0

        # Toggling YOLO back on restores the original detector live
        _apply_live_settings(ctx, {"perception": {"yolo_enabled": True}})
        assert not isinstance(perception.detector, _NullDetector)

        # Crew roles are forbidden from calling /horus/settings directly
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=board_app), base_url="http://test") as bclient:
            denied = await bclient.post(
                "/horus/settings",
                headers={"Authorization": "Bearer planner-tok"},
                json={"executor": {"control_hz": 12.0}},
            )
            assert denied.status_code == 403

        await supervisor.close()

    asyncio.run(run())


def test_async_detector_does_not_block_30fps_camera_capture_loop() -> None:
    import time
    import numpy as np
    from horus.perception.pipeline import PerceptionSystem
    from horus.perception.tracker import PersistentTracker
    from horus.perception.tracks import TrackerConfig
    from horus.perception.types import Detection, Frame

    class _SlowDetector:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, image):
            self.calls += 1
            time.sleep(0.12)
            return (Detection(bbox=(10.0, 10.0, 40.0, 60.0), confidence=0.9, class_name="person", class_id=0),)

    det = _SlowDetector()
    ps = PerceptionSystem(
        det,
        PersistentTracker(TrackerConfig()),
        detector_max_fps=5.0,
    )
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    try:
        t0 = time.perf_counter()
        for idx in range(1, 11):
            ps.process_frame(Frame(frame_id=idx, timestamp=float(idx) * 0.033, image=img))
        elapsed = time.perf_counter() - t0
        # 10 frames must not wait for 10 * 120ms synchronous detections.
        assert elapsed < 0.1
        time.sleep(0.18)
        obs = ps.process_frame(Frame(frame_id=11, timestamp=0.4, image=img))
        assert det.calls >= 1
        assert len(obs.candidates) == 1
    finally:
        ps.close()
