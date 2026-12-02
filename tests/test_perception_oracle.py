"""The GTA oracle: game-truth detections matched to camera frames by game frame (no model weights)."""

from __future__ import annotations

import json
import socket
import threading
import time

import numpy as np
import pytest

from horus.perception import Frame, PerceptionSystem, PersistentTracker, TrackerConfig
from horus.perception.camera import CameraConfig, OpenCVCameraReader
from horus.perception.gta_stream import GtaFrameHeader
from horus.perception.oracle import OracleDetector, OracleFeed, OracleFrame, OracleObject, parse_datagram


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
        b'{"v": 2, "game_frame": 1, "pose_seq": 1, "width": 1, "height": 1, "objects": []}',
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
