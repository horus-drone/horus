"""The GTA oracle: game-truth detections matched to camera frames by game frame (no model weights)."""

from __future__ import annotations

import asyncio
import json
import socket
import struct
import threading
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from horus.commander.server import create_app
from horus.mcp_server.server import BearerTokenASGI, _apply_live_settings
from horus.perception import Frame, PerceptionSystem, PersistentTracker, TrackerConfig, render_set_of_marks
from horus.perception.camera import CameraConfig, OpenCVCameraReader
from horus.perception.gta_stream import GtaFrameHeader
from horus.perception.oracle import (
    STATE_BGR,
    OracleDetector,
    OracleFeed,
    OracleFrame,
    OracleObject,
    encode_control,
    parse_datagram,
)
from horus.perception.render import render_live_view
from horus.studio.settings import StudioSettingsStore
from horus.studio.supervisor import StudioSupervisor


def _datagram(game_frame: int, objects: list[dict], *, width: int = 1280, height: int = 720) -> bytes:
    return json.dumps(
        {"v": 1, "game_frame": game_frame, "pose_seq": 7, "width": width, "height": height, "objects": objects}
    ).encode()


def _obj(entity: int, bbox: list[float], cls: str = "person", distance: float = 10.0) -> dict:
    return {"id": entity, "class": cls, "model": 99, "bbox": bbox, "distance_m": distance}


def _frame(objects: tuple[OracleObject, ...], game_frame: int = 1) -> OracleFrame:
    return OracleFrame(game_frame=game_frame, pose_seq=0, width=1280, height=720, objects=objects)


def test_datagram_parses_into_objects_and_scales_to_the_image() -> None:
    frame = parse_datagram(_datagram(5121, [_obj(1234, [128, 72, 256, 144], "vehicle", 12.35)]))
    assert frame.game_frame == 5121 and frame.pose_seq == 7
    assert frame.objects == (OracleObject(1234, "vehicle", 99, (128.0, 72.0, 256.0, 144.0), 12.35),)
    (detection,) = frame.detections(640, 360)
    assert detection.bbox == (64.0, 36.0, 128.0, 72.0)
    assert detection.class_name == "vehicle" and detection.confidence == 1.0
    assert detection.attributes == {"entity_id": 1234, "distance_m": 12.35, "game_frame": 5121}


@pytest.mark.parametrize(
    "data",
    [
        b"not json",
        b'{"v": 3, "game_frame": 1, "pose_seq": 1, "width": 1, "height": 1, "objects": []}',
        _datagram(1, [_obj(1, [0, 0, 1, 1], "tree")]),
        _datagram(1, [{"id": 1, "class": "person", "bbox": [0, 0, 1, 1], "distance_m": 1}]),
        _datagram(1, [], width=0),
    ],
    ids=["not-json", "version", "class", "missing-model", "zero-width"],
)
def test_bad_datagrams_are_rejected(data: bytes) -> None:
    with pytest.raises(ValueError):
        parse_datagram(data)


def test_feed_receives_udp_and_matches_only_the_exact_game_frame() -> None:
    feed = OracleFeed(port=0).start()
    try:
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sender.sendto(b"garbage", ("127.0.0.1", feed.port))
        sender.sendto(_datagram(10, [_obj(1, [0, 0, 10, 10])]), ("127.0.0.1", feed.port))
        sender.close()
        found = feed.frame(10, wait_s=2.0)
        assert found is not None and found.objects[0].entity_id == 1
        # Another frame's detections are never handed out, even the newest ones.
        assert feed.frame(11, wait_s=0.0) is None
        assert feed.status()["rejected"] == 1 and feed.status()["latest_game_frame"] == 10
    finally:
        feed.close()


def test_feed_waits_for_a_late_datagram_and_forgets_old_frames() -> None:
    feed = OracleFeed(port=0, history=2)
    threading.Timer(0.05, feed.put, args=(_frame((), game_frame=3),)).start()
    assert feed.frame(3, wait_s=2.0) is not None
    feed.put(_frame((), game_frame=4))
    feed.put(_frame((), game_frame=5))
    assert feed.frame(3, wait_s=0.0) is None and feed.frame(5, wait_s=0.0) is not None


def test_camera_frames_carry_the_gta_game_frame() -> None:
    class Capture:
        last_header = GtaFrameHeader(1, 0, 4, 4, True, 0, 7, 4242)

        def read(self):
            return True, np.zeros((4, 4, 3), np.uint8)

    reader = OpenCVCameraReader(CameraConfig(source="gta://127.0.0.1:5610", fps_cap=1000.0))
    reader._capture = Capture()
    assert reader.read().game_frame == 4242


def test_pipeline_tracks_follow_entities_not_boxes() -> None:
    feed = OracleFeed(port=0)
    system = PerceptionSystem(OracleDetector(feed), PersistentTracker(TrackerConfig()))
    image = np.zeros((720, 1280, 3), np.uint8)
    left, right = [100, 100, 200, 400], [110, 100, 210, 400]
    feed.put(_frame((OracleObject(1, "person", 0, tuple(left), 9.0), OracleObject(2, "person", 0, tuple(right), 11.0)), 1))
    first = system.process_frame(Frame(frame_id=1, timestamp=time.monotonic(), image=image, game_frame=1))
    ids = {c.attributes["entity_id"]: c.id for c in first.candidates}
    assert len(ids) == 2
    # The two swap boxes: box overlap alone would swap their track IDs.
    feed.put(_frame((OracleObject(1, "person", 0, tuple(right), 9.0), OracleObject(2, "person", 0, tuple(left), 11.0)), 2))
    second = system.process_frame(Frame(frame_id=2, timestamp=time.monotonic(), image=image, game_frame=2))
    assert {c.attributes["entity_id"]: c.id for c in second.candidates} == ids
    assert {c.id: c.bbox for c in second.candidates}[ids[1]] == tuple(map(float, right))
    # A frame without its datagram (or without a game frame) has no detections.
    third = system.process_frame(Frame(frame_id=3, timestamp=time.monotonic(), image=image, game_frame=99))
    assert not any(c.frame_id == 3 for c in third.candidates)
    assert OracleDetector(feed).detect_frame(Frame(frame_id=4, timestamp=0.0, image=image)) == []


def test_raw_frame_consumers_get_the_game_frame() -> None:
    feed = OracleFeed(port=0)
    system = PerceptionSystem(OracleDetector(feed), PersistentTracker(TrackerConfig()), oracle_feed=feed)
    seen = []
    system.set_raw_frame_callback(lambda *args: seen.append(args[3]))
    system.process_frame(Frame(frame_id=1, timestamp=0.0, image=np.zeros((8, 8, 3), np.uint8), game_frame=77))
    assert seen == [77]


def test_turning_off_yolo_keeps_game_truth() -> None:
    feed = OracleFeed(port=0)
    detector = OracleDetector(feed)
    system = PerceptionSystem(detector, PersistentTracker(TrackerConfig()), oracle_feed=feed)
    assert system.set_yolo_enabled(False) is False
    assert system.detector is detector


def test_v2_datagram_and_four_state_transitions() -> None:
    raw = json.dumps(
        {
            "v": 2,
            "game_frame": 10,
            "pose_seq": 2,
            "width": 1280,
            "height": 720,
            "classes": ["person", "vehicle"],
            "hidden": True,
            "picked": [20],
            "objects": [
                {"id": 10, "class": "person", "model": 1, "bbox": [100, 100, 200, 300], "distance_m": 12.0, "seen": True},
                {"id": 20, "class": "vehicle", "model": 2, "bbox": [300, 100, 500, 300], "distance_m": 25.0, "seen": False},
            ],
        }
    ).encode()
    parsed = parse_datagram(raw)
    assert parsed.classes == ("person", "vehicle") and parsed.hidden is True and parsed.picked == (20,)
    # Blocked entity (seen=False) is excluded from AI detections().
    assert [d.attributes["entity_id"] for d in parsed.detections(1280, 720)] == [10]

    feed = OracleFeed(port=0)
    # Frame 10: 10 is seen, 20 (picked) is blocked and never seen before -> unseen.
    feed.put(parsed)
    by_id = {o.entity_id: o.state for o in feed.latest().objects}
    assert by_id == {10: "seen", 20: "unseen"}

    # Frame 11: 20 becomes seen, 10 becomes blocked (not picked/tracked -> cached).
    feed.put(
        OracleFrame(
            game_frame=11,
            pose_seq=3,
            width=1280,
            height=720,
            classes=("person", "vehicle"),
            hidden=True,
            picked=(20,),
            objects=(
                OracleObject(10, "person", 1, (100, 100, 200, 300), 12.0, seen=False),
                OracleObject(20, "vehicle", 2, (300, 100, 500, 300), 25.0, seen=True),
            ),
        )
    )
    by_id = {o.entity_id: o.state for o in feed.latest().objects}
    assert by_id == {10: "cached", 20: "seen"}

    # Frame 12: 20 (picked) is blocked again -> continuous view broken -> lost!
    feed.put(
        OracleFrame(
            game_frame=12,
            pose_seq=4,
            width=1280,
            height=720,
            classes=("person", "vehicle"),
            hidden=True,
            picked=(20,),
            objects=(
                OracleObject(10, "person", 1, (100, 100, 200, 300), 12.0, seen=False),
                OracleObject(20, "vehicle", 2, (300, 100, 500, 300), 25.0, seen=False),
            ),
        )
    )
    by_id = {o.entity_id: o.state for o in feed.latest().objects}
    assert by_id == {10: "cached", 20: "lost"}

    # Forgetting seen history returns blocked entities to unseen.
    feed.forget()
    feed.put(
        OracleFrame(
            game_frame=13,
            pose_seq=5,
            width=1280,
            height=720,
            classes=("person", "vehicle"),
            hidden=True,
            picked=(20,),
            objects=(OracleObject(20, "vehicle", 2, (300, 100, 500, 300), 25.0, seen=False),),
        )
    )
    assert feed.latest().objects[0].state == "unseen"


def test_control_datagram_encoding_and_udp_delivery() -> None:
    pkt = encode_control(7, ("person", "animal"), False, (55, 88))
    assert pkt[:4] == b"HORC"
    ver, seq, mask, flags, count, id1, id2 = struct.unpack("<5I2i", pkt[4:])
    assert (ver, seq, mask, flags, count, id1, id2) == (1, 7, 5, 0, 2, 55, 88)

    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(2.0)
    ctrl_port = receiver.getsockname()[1]
    feed = OracleFeed(port=0, control_port=ctrl_port)
    try:
        feed.set_ray_trace(classes=("vehicle",), hidden=False, picked=(42,))
        got = receiver.recv(1024)
        assert got[:4] == b"HORC"
        ver, _seq, mask, flags, count, eid = struct.unpack("<5I1i", got[4:])
        assert (ver, mask, flags, count, eid) == (1, 2, 0, 1, 42)
        status = feed.ray_trace_status()
        assert status["classes"] == ["vehicle"] and status["hidden"] is False and status["picked"] == [42]
    finally:
        receiver.close()


def test_render_draws_hidden_state_boxes_only_for_human_display() -> None:
    import cv2

    feed = OracleFeed(port=0)
    system = PerceptionSystem(OracleDetector(feed), PersistentTracker(TrackerConfig()), oracle_feed=feed)
    image = np.zeros((360, 640, 3), np.uint8)
    feed.put(
        OracleFrame(
            game_frame=1,
            pose_seq=1,
            width=640,
            height=360,
            classes=("person", "vehicle"),
            hidden=True,
            picked=(2,),
            objects=(
                OracleObject(1, "person", 0, (40, 40, 120, 140), 8.0, seen=True),
                OracleObject(2, "vehicle", 0, (300, 100, 420, 200), 15.0, seen=False),
            ),
        )
    )
    obs = system.process_frame(Frame(frame_id=1, timestamp=time.monotonic(), image=image, game_frame=1))
    # AI view (show_hidden=False): only entity 1 drawn; region around entity 2 stays black.
    ai_som = render_set_of_marks(obs.frame, max_dimension=640, show_hidden=False)
    ai_img = cv2.imdecode(np.frombuffer(ai_som.image_jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert len(ai_som.candidates) == 1
    assert ai_som.candidates[0]["attributes"]["oracle_state"] == "seen"
    assert int(ai_img[100:201, 300:421].max()) == 0

    # Human view (show_hidden=True): blocked entity 2 is drawn in unseen colour.
    human_som = render_set_of_marks(obs.frame, max_dimension=640, show_hidden=True)
    human_img = cv2.imdecode(np.frombuffer(human_som.image_jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert int(human_img[100:201, 300:421].max()) > 0
    # Live debug view also draws the blocked entity in unseen grey (LINE_AA may blend a few units).
    live_img = render_live_view(obs.frame, {}, detector_name="oracle")
    px = tuple(int(v) for v in live_img[100, 350])
    assert all(abs(a - b) <= 20 for a, b in zip(px, STATE_BGR["unseen"]))


def test_board_and_studio_oracle_endpoints(tmp_path) -> None:
    async def run() -> None:
        feed = OracleFeed(port=0, control_port=0)
        feed.put(
            OracleFrame(
                game_frame=5,
                pose_seq=1,
                width=1280,
                height=720,
                classes=("person", "vehicle", "animal", "object"),
                hidden=True,
                picked=(),
                objects=(OracleObject(77, "person", 1, (10, 10, 50, 90), 14.5, seen=True),),
            )
        )
        ctx = SimpleNamespace(perception=SimpleNamespace(oracle_feed=feed), control_mode_manager=None)
        board_app = BearerTokenASGI(
            lambda scope, receive, send: None,
            {"main": "board-tok"},
            settings_handler=lambda payload: _apply_live_settings(ctx, payload),
        )
        board_transport = httpx.ASGITransport(app=board_app)

        studio = StudioSupervisor(settings_store=StudioSettingsStore(tmp_path), runs_root=tmp_path)
        studio._state.lifecycle = "running"
        studio._state.mcp_url = "http://board/mcp"
        studio._active_mcp_token = "board-tok"
        await studio._http_client.aclose()
        studio._http_client = httpx.AsyncClient(transport=board_transport)

        class _Cmd:
            event_callback = None

        app = create_app(_Cmd(), "studio-tok", studio=studio)
        headers = {"Authorization": "Bearer studio-tok"}
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://studio") as client:
                r1 = await client.get("/api/studio/oracle", headers=headers)
                assert r1.status_code == 200
                data = r1.json()
                assert data["available"] is True and data["receiving"] is True
                assert data["entities"][0]["id"] == 77 and data["entities"][0]["state"] == "seen"

                r2 = await client.post(
                    "/api/studio/oracle",
                    headers=headers,
                    json={"classes": ["person"], "hidden": False, "picked": [77, 999]},
                )
                assert r2.status_code == 200
                d2 = r2.json()
                assert d2["classes"] == ["person"] and d2["hidden"] is False and d2["picked"] == [77, 999]
                by_id = {e["id"]: e for e in d2["entities"]}
                assert by_id[77]["picked"] is True and by_id[77]["state"] == "seen"
                assert by_id[999]["picked"] is True and by_id[999]["state"] == "unseen"

                bad = await client.post("/api/studio/oracle", headers=headers, json={"classes": ["dragon"]})
                assert bad.status_code == 400
        finally:
            await studio.close()

    asyncio.run(run())
