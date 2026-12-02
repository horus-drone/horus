"""Game-truth detections from GTA V (HorusGta.dll's oracle, gta/horus_mod/README.md "Oracle").

Every drone-camera tick the mod sends one UDP datagram of JSON::

    {"v": 1, "game_frame": 5121, "pose_seq": 908, "width": 1280, "height": 720,
     "objects": [{"id": 1234, "class": "person", "model": 4000000000,
                  "bbox": [x1, y1, x2, y2], "distance_m": 12.35}, ...]}

An object is in it when it is within range, its model box lands in the frame, and a ray from it
reaches the camera. ``game_frame`` is the value ``horus_capture.asi`` stamps on the same frame's
header, so :class:`OracleFeed` hands each camera frame exactly its own detections. The datagram is
sent before the frame is presented, so it normally waits in the feed when the frame arrives.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import logging
import socket
import threading
import time
from typing import Any

from .types import Detection, Frame

DEFAULT_PORT = 5616
VERSION = 1
CLASSES = ("person", "vehicle", "animal", "object")
_MAX_DATAGRAM = 65535

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OracleObject:
    """One game entity in the frame; ``bbox`` is in pixels of the datagram's width x height."""

    entity_id: int
    class_name: str
    model: int
    bbox: tuple[float, float, float, float]
    distance_m: float


@dataclass(frozen=True, slots=True)
class OracleFrame:
    """The detections of one rendered drone-camera frame."""

    game_frame: int
    pose_seq: int
    width: int
    height: int
    objects: tuple[OracleObject, ...]

    def detections(self, width: int, height: int) -> list[Detection]:
        """The objects as :class:`Detection` boxes in a ``width`` x ``height`` image."""
        sx, sy = width / self.width, height / self.height
        return [
            Detection(
                bbox=(o.bbox[0] * sx, o.bbox[1] * sy, o.bbox[2] * sx, o.bbox[3] * sy),
                confidence=1.0,
                class_name=o.class_name,
                class_id=CLASSES.index(o.class_name),
                attributes={"entity_id": o.entity_id, "distance_m": o.distance_m, "game_frame": self.game_frame},
            )
            for o in self.objects
        ]


def parse_datagram(data: bytes) -> OracleFrame:
    """Decode one oracle datagram; ``ValueError`` when it is not a valid version-1 datagram."""
    try:
        doc = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"oracle datagram is not JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("v") != VERSION:
        raise ValueError(f"oracle datagram version is not {VERSION}")
    try:
        width, height = int(doc["width"]), int(doc["height"])
        if width <= 0 or height <= 0:
            raise ValueError("oracle datagram frame size must be positive")
        objects = []
        for item in doc["objects"]:
            class_name = str(item["class"])
            if class_name not in CLASSES:
                raise ValueError(f"oracle class {class_name!r} is not one of {', '.join(CLASSES)}")
            x1, y1, x2, y2 = (float(v) for v in item["bbox"])
            objects.append(
                OracleObject(
                    entity_id=int(item["id"]),
                    class_name=class_name,
                    model=int(item["model"]),
                    bbox=(x1, y1, x2, y2),
                    distance_m=float(item["distance_m"]),
                )
            )
        return OracleFrame(
            game_frame=int(doc["game_frame"]),
            pose_seq=int(doc["pose_seq"]),
            width=width,
            height=height,
            objects=tuple(objects),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"oracle datagram is missing or mistypes a field: {exc}") from exc


class OracleFeed:
    """Receive oracle datagrams on UDP ``host:port`` and keep the last ``history`` frames by game frame."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, *, history: int = 256) -> None:
        self.host, self.port = host, port
        self._history = history
        self._frames: OrderedDict[int, OracleFrame] = OrderedDict()
        self._latest: OracleFrame | None = None
        self._cond = threading.Condition()
        self._socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self.received = 0
        self.rejected = 0

    def start(self) -> "OracleFeed":
        """Bind the socket and start the receiver thread; safe to call again."""
        if self._thread is not None:
            return self
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self.host, self.port))
        self.port = sock.getsockname()[1]   # port 0 binds a free one
        sock.settimeout(0.5)
        self._socket = sock
        self._thread = threading.Thread(target=self._run, name="horus-oracle", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        sock, self._socket = self._socket, None
        if sock is not None:
            sock.close()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            sock = self._socket
            if sock is None:
                return
            try:
                data = sock.recv(_MAX_DATAGRAM)
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                self.put(parse_datagram(data))
            except ValueError as exc:
                self.rejected += 1
                if self.rejected == 1:
                    log.warning("oracle: rejected a datagram (%s); further rejections are only counted", exc)

    def put(self, frame: OracleFrame) -> None:
        """Store one frame's detections (the receiver thread calls this)."""
        with self._cond:
            self._frames[frame.game_frame] = frame
            self._frames.move_to_end(frame.game_frame)
            while len(self._frames) > self._history:
                self._frames.popitem(last=False)
            self._latest = frame
            self.received += 1
            self._cond.notify_all()

    def frame(self, game_frame: int, *, wait_s: float = 0.05) -> OracleFrame | None:
        """The detections of ``game_frame``, waiting up to ``wait_s`` for a late datagram; None if none came."""
        deadline = time.monotonic() + wait_s
        with self._cond:
            while True:
                found = self._frames.get(game_frame)
                if found is not None:
                    return found
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def latest(self) -> OracleFrame | None:
        with self._cond:
            return self._latest

    def status(self) -> dict[str, Any]:
        latest = self.latest()
        return {
            "endpoint": f"udp://{self.host}:{self.port}",
            "received": self.received,
            "rejected": self.rejected,
            "latest_game_frame": None if latest is None else latest.game_frame,
        }


class OracleDetector:
    """Classic-perception detector (``perception.detector_model: oracle``) backed by an :class:`OracleFeed`.

    ``detect_frame`` returns exactly the frame's own detections (matched by its ``game_frame``);
    a frame with no oracle datagram has no detections.
    """

    model_id = "oracle"

    def __init__(self, feed: OracleFeed) -> None:
        self.feed = feed

    def detect_frame(self, frame: Frame) -> list[Detection]:
        if frame.game_frame is None:
            return []
        found = self.feed.frame(frame.game_frame)
        if found is None:
            return []
        height, width = frame.image.shape[:2]
        return found.detections(int(width), int(height))
