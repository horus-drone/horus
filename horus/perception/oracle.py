"""Game-truth detections from GTA V (HorusGta.dll's oracle, gta/horus_mod/README.md "Oracle").

Every drone-camera tick the mod sends one UDP datagram of JSON::

    {"v": 2, "game_frame": 5121, "pose_seq": 908, "width": 1280, "height": 720,
     "classes": ["person", "vehicle"], "hidden": true, "picked": [1234],
     "objects": [{"id": 1234, "class": "person", "model": 4000000000,
                  "bbox": [x1, y1, x2, y2], "distance_m": 12.35, "seen": true}, ...]}

An object is in it when it is within range, its model box lands in the frame, and it is either of
a ray-traced class or picked. ``seen`` says whether a ray from it reaches the camera; blocked ones
(behind terrain, buildings, cars, people or props) are only sent with ``hidden`` on or when
picked. ``classes``, ``hidden`` and ``picked`` echo what the mod is ray tracing right now; HORUS
changes them with a control datagram (:func:`encode_control`) to the mod's ``[oracle] control``
port. Version-1 datagrams (no ``seen``: every object seen) are still read.

``game_frame`` is the value ``horus_capture.asi`` stamps on the same frame's header, so
:class:`OracleFeed` hands each camera frame exactly its own detections. The datagram is sent
before the frame is presented, so it normally waits in the feed when the frame arrives.

The feed gives every entity a state for each frame:

- ``seen``: a ray reaches it in this frame.
- ``unseen``: not seen since the feed started (or since :meth:`OracleFeed.forget`).
- ``lost``: seen before, not now, and watched (picked, or locked by Autonomous Vision Mode):
  the mission's continuous view of it broke.
- ``cached``: seen before, not now, and not watched: remembered, not followed.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import json
import logging
import socket
import struct
import threading
import time
from typing import Any, Iterable

from .types import Detection, Frame, OracleMark

DEFAULT_PORT = 5616
CONTROL_PORT = 5617
VERSIONS = (1, 2)
CLASSES = ("person", "vehicle", "animal", "object")
STATES = ("seen", "unseen", "cached", "lost")
# Box colours by state, as hex for the Studio and BGR for OpenCV.
STATE_COLORS = {"seen": "#28dc50", "unseen": "#9aa0a6", "cached": "#ffbf00", "lost": "#ff3b30"}
STATE_BGR = {state: (int(c[5:7], 16), int(c[3:5], 16), int(c[1:3], 16)) for state, c in STATE_COLORS.items()}
MAX_PICKED = 64
_MAX_DATAGRAM = 65535
_CONTROL_MAGIC = b"HORC"
_CONTROL_VERSION = 1
_CONTROL_RESEND_S = 1.0
_MEMORY = 4096

log = logging.getLogger(__name__)


def encode_control(seq: int, classes: Iterable[str], hidden: bool, picked: Iterable[int]) -> bytes:
    """The mod's control datagram: magic "HORC" | u32 version 1 | u32 seq | u32 class bits
    (person 1, vehicle 2, animal 4, object 8) | u32 flags (1 = report hidden) | u32 count |
    count x i32 picked entity handles; little-endian."""
    mask = 0
    for name in classes:
        mask |= 1 << CLASSES.index(name)
    ids = [int(i) for i in picked][:MAX_PICKED]
    return _CONTROL_MAGIC + struct.pack(
        f"<5I{len(ids)}i", _CONTROL_VERSION, seq & 0xFFFFFFFF, mask, 1 if hidden else 0, len(ids), *ids
    )


@dataclass(frozen=True, slots=True)
class OracleObject:
    """One game entity in the frame; ``bbox`` is in pixels of the datagram's width x height."""

    entity_id: int
    class_name: str
    model: int
    bbox: tuple[float, float, float, float]
    distance_m: float
    seen: bool = True
    state: str = "seen"


@dataclass(frozen=True, slots=True)
class OracleFrame:
    """The objects of one rendered drone-camera frame and what the mod was ray tracing."""

    game_frame: int
    pose_seq: int
    width: int
    height: int
    objects: tuple[OracleObject, ...]
    classes: tuple[str, ...] | None = None
    hidden: bool | None = None
    picked: tuple[int, ...] = ()

    def detections(self, width: int, height: int) -> list[Detection]:
        """The seen objects as :class:`Detection` boxes in a ``width`` x ``height`` image."""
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
            if o.seen
        ]


def parse_datagram(data: bytes) -> OracleFrame:
    """Decode one oracle datagram; ``ValueError`` when it is not a valid version-1 or 2 datagram."""
    try:
        doc = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"oracle datagram is not JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("v") not in VERSIONS:
        raise ValueError(f"oracle datagram version is not one of {VERSIONS}")
    try:
        width, height = int(doc["width"]), int(doc["height"])
        if width <= 0 or height <= 0:
            raise ValueError("oracle datagram frame size must be positive")
        objects = []
        for item in doc["objects"]:
            class_name = _class(item["class"])
            x1, y1, x2, y2 = (float(v) for v in item["bbox"])
            seen = item.get("seen", True)
            if not isinstance(seen, bool):
                raise ValueError("oracle object seen must be true or false")
            objects.append(
                OracleObject(
                    entity_id=int(item["id"]),
                    class_name=class_name,
                    model=int(item["model"]),
                    bbox=(x1, y1, x2, y2),
                    distance_m=float(item["distance_m"]),
                    seen=seen,
                    state="seen" if seen else "unseen",
                )
            )
        classes = doc.get("classes")
        hidden = doc.get("hidden")
        if hidden is not None and not isinstance(hidden, bool):
            raise ValueError("oracle datagram hidden must be true or false")
        return OracleFrame(
            game_frame=int(doc["game_frame"]),
            pose_seq=int(doc["pose_seq"]),
            width=width,
            height=height,
            objects=tuple(objects),
            classes=None if classes is None else tuple(_class(c) for c in classes),
            hidden=hidden,
            picked=tuple(int(i) for i in doc.get("picked", ())),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"oracle datagram is missing or mistypes a field: {exc}") from exc


def _class(value: Any) -> str:
    name = str(value)
    if name not in CLASSES:
        raise ValueError(f"oracle class {name!r} is not one of {', '.join(CLASSES)}")
    return name


class OracleFeed:
    """Receive oracle datagrams on UDP ``host:port`` and keep the last ``history`` frames by game frame.

    It also remembers which entities were ever seen (for the per-frame state), and, once
    :meth:`set_ray_trace` was called, keeps the mod's ray-trace choice in place by sending it to
    ``host:control_port`` and again every second (a reloaded mod starts from its ini).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        *,
        control_port: int = CONTROL_PORT,
        history: int = 256,
    ) -> None:
        self.host, self.port = host, port
        self.control_port = control_port
        self._history = history
        self._frames: OrderedDict[int, OracleFrame] = OrderedDict()
        self._latest: OracleFrame | None = None
        self._cond = threading.Condition()
        self._socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._last_seen: OrderedDict[int, int] = OrderedDict()
        self._tracked: frozenset[int] = frozenset()
        self._control: tuple[tuple[str, ...], bool, tuple[int, ...]] | None = None
        self._control_seq = 0
        self._control_sent_at = 0.0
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
                continue
            if self._control is not None and time.monotonic() - self._control_sent_at >= _CONTROL_RESEND_S:
                self._send_control()

    def put(self, frame: OracleFrame) -> None:
        """Store one frame (the receiver thread calls this), giving each object its state."""
        with self._cond:
            picked_now = self._control[2] if self._control is not None else frame.picked
            watched = self._tracked.union(frame.picked, picked_now)
            objects = tuple(replace(o, state=self._state(o.entity_id, o.seen, watched)) for o in frame.objects)
            for o in objects:
                if o.seen:
                    self._last_seen[o.entity_id] = frame.game_frame
                    self._last_seen.move_to_end(o.entity_id)
            while len(self._last_seen) > _MEMORY:
                self._last_seen.popitem(last=False)
            frame = replace(frame, objects=objects)
            self._frames[frame.game_frame] = frame
            self._frames.move_to_end(frame.game_frame)
            while len(self._frames) > self._history:
                self._frames.popitem(last=False)
            self._latest = frame
            self.received += 1
            self._cond.notify_all()

    def _state(self, entity_id: int, seen: bool, watched: Iterable[int]) -> str:
        if seen:
            return "seen"
        if entity_id not in self._last_seen:
            return "unseen"
        return "lost" if entity_id in watched else "cached"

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

    def marks(self, game_frame: int, width: int, height: int, entity_ids: Iterable[int] = ()) -> tuple[OracleMark, ...]:
        """Every object of ``game_frame`` (seen or blocked) as a box in a ``width`` x ``height``
        image with its state, then each of ``entity_ids`` not in that frame with no box and its
        state from memory. Empty when the frame has no datagram."""
        found = self.frame(game_frame, wait_s=0.0)
        if found is None:
            return ()
        sx, sy = width / found.width, height / found.height
        marks = [
            OracleMark(o.entity_id, o.class_name, (o.bbox[0] * sx, o.bbox[1] * sy, o.bbox[2] * sx, o.bbox[3] * sy), o.state)
            for o in found.objects
        ]
        present = {o.entity_id for o in found.objects}
        with self._cond:
            picked_now = self._control[2] if self._control is not None else found.picked
            watched = self._tracked.union(found.picked, picked_now)
            for eid in entity_ids:
                if eid not in present:
                    marks.append(OracleMark(eid, "", None, self._state(eid, False, watched)))
                    present.add(eid)
        return tuple(marks)

    def set_tracked(self, entity_ids: Iterable[int]) -> None:
        """Entities the mission follows (Autonomous Vision Mode's lock): out of view they are ``lost``."""
        with self._cond:
            self._tracked = frozenset(int(i) for i in entity_ids)

    def forget(self) -> None:
        """Forget which entities were seen: every one not in view is ``unseen`` again."""
        with self._cond:
            self._last_seen.clear()

    def set_ray_trace(
        self,
        *,
        classes: Iterable[str] | None = None,
        hidden: bool | None = None,
        picked: Iterable[int] | None = None,
    ) -> None:
        """Change what the mod ray traces; a value left None keeps the current one (the last one
        set, else what the latest datagram reports, else every class, hidden on, nothing picked)."""
        new_classes = None if classes is None else tuple(c for c in CLASSES if c in {_class(c) for c in classes})
        new_picked = None if picked is None else tuple(dict.fromkeys(int(i) for i in picked))
        if new_picked is not None and len(new_picked) > MAX_PICKED:
            raise ValueError(f"at most {MAX_PICKED} entities can be picked")
        with self._cond:
            cur_classes, cur_hidden, cur_picked = self._control or self._reported()
            self._control = (
                cur_classes if new_classes is None else new_classes,
                cur_hidden if hidden is None else bool(hidden),
                cur_picked if new_picked is None else new_picked,
            )
        self._send_control()

    def _reported(self) -> tuple[tuple[str, ...], bool, tuple[int, ...]]:
        latest = self._latest
        if latest is None or latest.classes is None:
            return CLASSES, True, ()
        return latest.classes, bool(latest.hidden), latest.picked

    def _send_control(self) -> None:
        with self._cond:
            if self._control is None:
                return
            self._control_seq += 1
            datagram = encode_control(self._control_seq, *self._control)
            self._control_sent_at = time.monotonic()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.sendto(datagram, (self.host, self.control_port))
        except OSError as exc:
            log.debug("oracle: control datagram not sent: %s", exc)

    def ray_trace_status(self) -> dict[str, Any]:
        """What is ray traced and every entity of the latest frame (and every picked or locked one
        out of view) with its state, for the Studio's ray-tracing card."""
        with self._cond:
            latest = self._latest
            classes, hidden, picked = self._control or self._reported()
            tracked = self._tracked
            watched = tracked.union(picked)
            entities = []
            present: set[int] = set()
            for o in latest.objects if latest is not None else ():
                present.add(o.entity_id)
                entities.append({
                    "id": o.entity_id, "class": o.class_name, "model": o.model, "distance_m": o.distance_m,
                    "state": o.state, "in_view": True, "picked": o.entity_id in picked,
                    "tracked": o.entity_id in tracked,
                })
            for eid in (*picked, *tracked):
                if eid not in present:
                    present.add(eid)
                    entities.append({
                        "id": eid, "class": None, "model": None, "distance_m": None,
                        "state": self._state(eid, False, watched), "in_view": False,
                        "picked": eid in picked, "tracked": eid in tracked,
                    })
            return {
                "available": True,
                "receiving": latest is not None,
                "game_frame": None if latest is None else latest.game_frame,
                "classes": list(classes),
                "hidden": hidden,
                "picked": list(picked),
                "tracked": sorted(tracked),
                "applied": latest is not None and latest.classes is not None
                and (list(latest.classes), latest.hidden, list(latest.picked)) == (list(classes), hidden, list(picked)),
                "entities": entities,
                "colors": dict(STATE_COLORS),
            }

    def status(self) -> dict[str, Any]:
        latest = self.latest()
        return {
            "endpoint": f"udp://{self.host}:{self.port}",
            "control": f"udp://{self.host}:{self.control_port}",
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
