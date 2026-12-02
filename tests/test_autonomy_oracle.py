from __future__ import annotations

import asyncio
import json
import sys
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from horus.autonomy import models
from horus.autonomy.control_mode_manager import ControlModeManager
from horus.autonomy.grounding_service import LocateTargetResult, MockGroundingProvider
from horus.autonomy.vision_engine import VisionEngine, render_hud_jpeg
from horus.mcp_server import autonomy as tools
from horus.mcp_server.server import _apply_live_settings
from horus.perception.oracle import OracleFeed, OracleFrame, OracleObject
from horus.studio.settings import StudioSettingsStore
from horus.studio.supervisor import StudioSupervisor
from tests.fakes import FakeFlight


class FakeFeed:
    def __init__(self) -> None:
        self.frames: dict[int, OracleFrame] = {}
        self.requests: list[int] = []

    def add(self, game_frame: int, *objects: OracleObject) -> None:
        self.frames[game_frame] = OracleFrame(game_frame, game_frame + 1000, 100, 100, objects)

    def frame(self, game_frame: int) -> OracleFrame | None:
        self.requests.append(game_frame)
        return self.frames.get(game_frame)

    def latest(self) -> OracleFrame:
        pytest.fail("The newest datagram is not a substitute for an exact image match.")


class FakePerception:
    def __init__(self, feed: FakeFeed) -> None:
        self.oracle_feed = feed
        self.callback = None
        self.mode = None

    def set_raw_frame_callback(self, callback) -> None:
        self.callback = callback

    def set_mode(self, mode: str) -> None:
        self.mode = mode


def _object(entity_id: int, bbox: tuple[float, float, float, float], distance: float, kind: str = "person") -> OracleObject:
    return OracleObject(entity_id, kind, 0, bbox, distance)


@pytest.fixture
def bgr():
    return np.zeros((200, 300, 3), dtype=np.uint8)


@pytest.fixture
def oracle_manager(tmp_path, monkeypatch):
    monkeypatch.setenv("HORUS_AUTONOMY_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("HORUS_AUTONOMY_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setitem(sys.modules, "torch", None)

    def no_sam(*args, **kwargs):
        pytest.fail("GTA should not check or load SAM 2.")

    monkeypatch.setattr(models, "check_sam2_available", no_sam)
    monkeypatch.setattr(models, "resolve_sam2_model_path", no_sam)
    monkeypatch.setitem(sys.modules, "horus.autonomy.dam4sam_tracker", None)
    feed = FakeFeed()
    flight = FakeFlight(armed=True, mode="GUIDED")
    perception = FakePerception(feed)
    manager = ControlModeManager(flight, perception=perception, initial_mode="classic", initial_grounding_provider="agent")
    try:
        yield manager, perception, feed
    finally:
        manager.close()


def _push(manager, perception, frame_id, bgr, game_frame=None):
    assert perception.callback is not None
    if game_frame is None:
        perception.callback(frame_id, time.monotonic(), bgr)
    else:
        perception.callback(frame_id, time.monotonic(), bgr, game_frame)
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        snap = manager.vision.latest_snapshot()
        if snap is not None and snap.frame_id == frame_id:
            return snap
        time.sleep(0.005)
    pytest.fail(f"Frame {frame_id} was not processed")


def test_oracle_point_uses_smallest_box_and_bbox_uses_iou(bgr):
    feed = FakeFeed()
    feed.add(101, _object(7, (10, 10, 80, 90), 25, "vehicle"), _object(9, (20, 25, 40, 50), 6))
    engine = VisionEngine(oracle_feed=feed)
    engine.load_models()
    snap = engine.process_frame_sync(1, time.monotonic(), bgr, game_frame=101)
    assert snap.game_frame == 101
    assert snap.clearance_m is None and snap.advisory_obstacle_m is None

    point = engine.lock_target("person", point_norm=(0.3, 0.35))
    assert point.track_id == point.entity_id == 9
    assert point.visible and point.tracking_score == 1.0
    assert point.bbox_xyxy == (60, 50, 120, 100)
    assert point.distance_m == 6
    assert point.mask is None and point.object_score_logit is None

    box = engine.lock_target("vehicle", bbox_norm=(0.1, 0.1, 0.8, 0.9))
    assert box.entity_id == 7
    assert box.bbox_xyxy == (30, 20, 240, 180)
    assert box.distance_m == 25

    missing = engine.lock_target("empty", bbox_norm=(0.9, 0.9, 1.0, 1.0))
    assert not missing.visible and missing.entity_id is None
    assert missing.bbox_xyxy is None and engine.locked_target() is None
    assert feed.requests == [101]


def test_oracle_raw_callback_keeps_identity_and_uses_only_exact_game_frames(oracle_manager, bgr):
    manager, perception, feed = oracle_manager
    feed.add(201, _object(18, (20, 25, 40, 55), 18))
    feed.add(202, _object(18, (55, 35, 65, 60), 19), _object(19, (20, 25, 40, 55), 2))
    feed.add(203, _object(19, (58, 35, 67, 60), 3))
    feed.add(205, _object(18, (5, 25, 20, 45), 22))
    sw = manager.switch_mode("autonomy")
    assert sw["ok"] and sw["tracker"] == "oracle" and not sw["readiness"]["depth_ready"]
    assert manager.status()["tracker"] == "oracle" and perception.mode == "paused"

    first = _push(manager, perception, 4, bgr, 201)
    assert first.game_frame == 201
    assert manager.skills.lock_target(point=[0.3, 0.4])["lock"]["entity_id"] == 18
    second = _push(manager, perception, 7, bgr, 202)
    assert second.locked_target.track_id == 18
    assert second.locked_target.bbox_xyxy == (165, 70, 195, 120)
    assert second.locked_target.distance_m == 19
    assert manager.vision.render_hud_snapshot_jpeg(phase="locked") == render_hud_jpeg(
        second.bgr_frame, second.locked_target, phase="locked"
    )

    for board_id, game_id in ((8, 203), (205, 204), (201, None)):
        snap = _push(manager, perception, board_id, bgr, game_id)
        lost = snap.locked_target
        assert lost.entity_id == 18 and not lost.visible and lost.tracker_state == "out_of_view"
        assert lost.bbox_xyxy is None and lost.distance_m is None and lost.to_dict()["bbox"] is None
        if game_id != 203:
            assert snap.candidate_dicts() == []
    assert feed.requests == [201, 202, 203, 204]
    assert _push(manager, perception, 12, bgr, 205).locked_target.entity_id == 18
    assert manager.status()["locked_target"]["visible"] is True


def test_candidate_readouts_and_historical_id_and_point_locks(oracle_manager, bgr):
    manager, perception, feed = oracle_manager
    feed.add(301, _object(18, (20, 25, 40, 55), 11), _object(19, (55, 35, 65, 60), 5, "vehicle"))
    feed.add(302, _object(18, (55, 35, 65, 60), 12), _object(19, (20, 25, 40, 55), 6, "vehicle"))
    assert manager.switch_mode("autonomy")["ok"]
    first = _push(manager, perception, 8, bgr, 301)
    ctx = SimpleNamespace(control_mode_manager=manager, flight=manager.flight)

    def metadata(blocks):
        return json.loads(blocks[-1].text)

    scan = manager.skills.scan_candidates()
    jpeg, rendered = manager.render_latest_frame(hud=True)
    capture = metadata(tools.capture_snapshot(ctx, include_hud=True))
    assert jpeg and scan["game_frame"] == rendered["game_frame"] == capture["game_frame"] == 301
    assert scan["frame_id"] == rendered["frame_id"] == capture["frame_id"] == 8
    assert scan["candidates"] == rendered["candidates"] == capture["candidates"]
    a, b = scan["candidates"]
    assert (a["id"], b["id"]) == (18, 19) and b["class_name"] == "vehicle"
    assert a["bbox"] == [60, 50, 120, 110.0]
    assert a["bbox_norm"] == [0.2, 0.25, 0.4, 0.55] and a["distance_m"] == 11

    _push(manager, perception, 9, bgr, 302)
    assert manager.vision.get_snapshot_by_id(8).game_frame == first.game_frame == 301
    locked = metadata(asyncio.run(tools.lock_target(ctx, candidate_id=b["id"], frame_id=8)))
    assert locked["status"] == "success" and locked["lock"]["track_id"] == 19
    assert locked["lock"]["distance_m"] == 6 and locked["frame_id"] == 9
    assert manager.skills.lock_target(candidate_id=123)["status"] == "not_found"

    seeded = manager.skills.lock_target(point=[60, 65], coord_space="pixels", frame_id=8)
    assert seeded["lock"]["entity_id"] == 18
    assert seeded["lock"]["bbox_norm"] == [0.55, 0.35, 0.65, 0.6]
    assert seeded["lock"]["distance_m"] == 12
    assert manager.skills.lock_target(point=[0.3, 0.4], frame_id=999)["status"] == "not_found"
    assert feed.requests == [301, 302]


def test_follow_locks_by_candidate_id_and_uses_game_range(oracle_manager, bgr, monkeypatch):
    manager, perception, feed = oracle_manager
    feed.add(350, _object(72, (40, 40, 60, 60), 12, "vehicle"))
    assert manager.switch_mode("autonomy")["ok"]
    _push(manager, perception, 15, bgr, 350)
    grounding = MockGroundingProvider()
    manager.skills.grounding = grounding
    vx = []
    set_command = manager.controller.set_command

    def record_command(forward, *args, **kwargs):
        vx.append(forward)
        return set_command(forward, *args, **kwargs)

    # A rangefinder ray at 3 m is not a reading for the vehicle 12 m away.
    monkeypatch.setattr("horus.autonomy.skills.resolve_forward_rangefinder_m", lambda *a, **k: 3.0)
    monkeypatch.setattr(manager.controller, "set_command", record_command)
    ctx = SimpleNamespace(control_mode_manager=manager, flight=manager.flight)
    result = asyncio.run(tools.follow_target(ctx, candidate_id=72, frame_id=15, follow_distance_m=6, duration_s=0.15))
    status = json.loads(result[-1].text)
    assert status["status"] == "success"
    assert status["lock"]["entity_id"] == 72 and status["lock"]["distance_m"] == 12
    assert any(forward > 0 for forward in vx)
    assert grounding.calls_mission == 0


def test_spotter_results_use_the_image_seen_before_the_call(oracle_manager, bgr):
    manager, perception, feed = oracle_manager
    feed.add(401, _object(2, (20, 20, 40, 40), 8))
    feed.add(402, _object(2, (70, 70, 90, 90), 9), _object(3, (20, 20, 40, 40), 2))
    assert manager.switch_mode("autonomy")["ok"]
    _push(manager, perception, 10, bgr, 401)

    def locate(jpeg, description):
        assert jpeg and description == "red shirt"
        _push(manager, perception, 11, bgr, 402)
        return LocateTargetResult(found=True, point_norm=(0.3, 0.3), confidence=0.95, reason="shirt", provider="mock")

    manager.skills.grounding = MockGroundingProvider(locate_fn=locate)
    found = manager.skills.locate_and_lock("red shirt", scan_360=False)
    assert found["status"] == "success"
    assert found["lock"]["entity_id"] == 2 and found["lock"]["distance_m"] == 9


def test_oracle_readiness_without_torch_even_with_depth_files(oracle_manager, tmp_path):
    manager, _, _ = oracle_manager
    for env in ("indoor", "outdoor"):
        path = tmp_path / "models" / f"depth-anything-{env}.safetensors"
        path.parent.mkdir(exist_ok=True)
        path.touch()
    ready = manager.readiness()
    assert ready["ready"] and not ready["depth_ready"]
    assert [item["id"] for item in ready["items"]] == ["oracle"]
    local = models.check_autonomy_readiness(tmp_path, oracle=True, grounding_provider="local", local_mode="external")
    assert not local["ready"] and [item["id"] for item in local["items"]] == ["oracle", "local_external"]
    assert manager.switch_mode("autonomy")["ok"]
    assert manager.status()["depth_residency_mode"] == "disabled"


def test_studio_uses_live_board_oracle_readiness(oracle_manager, tmp_path):
    manager, _, _ = oracle_manager
    ctx = SimpleNamespace(control_mode_manager=manager)

    async def run():
        supervisor = StudioSupervisor(settings_store=StudioSettingsStore(tmp_path / "studio"), runs_root=tmp_path / "runs")
        await supervisor._http_client.aclose()
        supervisor._state.lifecycle = "running"
        supervisor._state.mcp_url = "http://board.test/mcp"
        supervisor._active_mcp_token = "test-token"

        def board(request):
            if request.method == "GET":
                assert request.url.path == "/horus/autonomy"
                return httpx.Response(200, json=_apply_live_settings(ctx, {"_action": "status"}))
            assert request.url.path == "/horus/settings"
            return httpx.Response(200, json=_apply_live_settings(ctx, json.loads(request.content)))

        supervisor._http_client = httpx.AsyncClient(transport=httpx.MockTransport(board))
        try:
            switched = await supervisor.set_autonomy_mode(control_system="autonomy")
            assert switched["ok"] and switched["autonomy"]["tracker"] == "oracle"
            status = await supervisor.autonomy_status()
            assert status["tracker"] == "oracle" and status["readiness"]["ready"]
            assert [item["id"] for item in status["readiness"]["items"]] == ["oracle"]
        finally:
            await supervisor.close()

    asyncio.run(run())


def test_locked_oracle_target_becomes_lost_when_occluded(bgr):
    feed = OracleFeed(port=0, control_port=0)
    feed.put(
        OracleFrame(
            game_frame=501,
            pose_seq=1,
            width=300,
            height=200,
            objects=(
                OracleObject(10, "person", 1, (40, 40, 100, 140), 9.0, seen=True),
                OracleObject(20, "vehicle", 2, (160, 40, 260, 140), 18.0, seen=True),
            ),
        )
    )
    engine = VisionEngine(oracle_feed=feed)
    engine.load_models()
    engine.process_frame_sync(1, time.monotonic(), bgr, game_frame=501)
    locked = engine.lock_target("person", candidate_id=10)
    assert locked is not None and locked.entity_id == 10 and locked.visible
    assert feed.ray_trace_status()["tracked"] == [10]

    # Next frame: both 10 (locked) and 20 (unwatched) move behind a wall (seen=False).
    feed.put(
        OracleFrame(
            game_frame=502,
            pose_seq=2,
            width=300,
            height=200,
            objects=(
                OracleObject(10, "person", 1, (40, 40, 100, 140), 9.0, seen=False),
                OracleObject(20, "vehicle", 2, (160, 40, 260, 140), 18.0, seen=False),
            ),
        )
    )
    snap2 = engine.process_frame_sync(2, time.monotonic(), bgr, game_frame=502)
    assert snap2.locked_target is not None and not snap2.locked_target.visible
    states = {o.entity_id: o.state for o in feed.latest().objects}
    assert states == {10: "lost", 20: "cached"}
    jpeg = engine.render_hud_snapshot_jpeg(snapshot=snap2)
    assert jpeg is not None and len(jpeg) > 0
