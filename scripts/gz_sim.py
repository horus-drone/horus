"""Shared Gazebo Python bindings and simulation-clock support for drivers."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import IO, Any

# Gazebo protobuf-text messages are echoed one message at a time; this only bounds a
# pathological stream. A message that exceeds it is flushed (never silently truncated).
TOPIC_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
TOPIC_BODY_MARKERS = ("pose {", "real_time_factor:", "sim_time {", "contact {")
# The CLI never indents top-level fields, so only a message's own header starts a line.
_TOP_LEVEL_HEADER = b"\nheader {"

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _brace_delta(text: str) -> int:
    """Net protobuf-text brace delta of a line, ignoring braces inside quoted strings."""
    if "{" not in text and "}" not in text:
        return 0
    if '"' not in text:
        return text.count("{") - text.count("}")
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
    return depth


def topic_messages(lines: Iterable[str], *, max_message_bytes: int = TOPIC_MAX_MESSAGE_BYTES
                   ) -> Iterator[tuple[str, bool]]:
    """Split a ``gz topic -e`` protobuf-text stream into whole messages.

    Messages are delimited by blank lines, ``---`` markers or a top-level ``header {``
    once a body is present.  Nested ``header {`` blocks (every Pose_V entity has one)
    never split a message.  Yields ``(text, truncated)``; ``truncated`` is True only
    when one message exceeds ``max_message_bytes`` and had to be flushed early.
    """
    buffer: list[str] = []
    pending_bytes = 0
    depth = 0
    has_body = False

    def flush() -> str:
        nonlocal pending_bytes, depth, has_body
        text = "".join(buffer)
        buffer.clear()
        pending_bytes = 0
        depth = 0
        has_body = False
        return text

    for line in lines:
        stripped = line.strip()
        if stripped == "":
            if buffer and depth == 0:
                yield flush(), False
            continue
        if stripped == "---" or (stripped.startswith("header {") and depth == 0 and has_body):
            if buffer:
                yield flush(), False
            if stripped == "---":
                continue
        if not has_body and depth == 0 and stripped.startswith(TOPIC_BODY_MARKERS):
            has_body = True
        depth = max(0, depth + _brace_delta(line))
        buffer.append(line)
        pending_bytes += len(line)
        if pending_bytes > max_message_bytes:
            yield flush(), True
    if buffer:
        yield flush(), False


def latest_messages(stream: IO[bytes], *, chunk_bytes: int = 1 << 20,
                    max_message_bytes: int = TOPIC_MAX_MESSAGE_BYTES) -> Iterator[str]:
    """Newest whole message per read of a ``gz topic -e`` stream, skipping any backlog.

    For streams whose every message starts with a top-level ``header {`` (Pose_V), where
    only the current state matters.  A full world ``pose/info`` echo can outrun line-by-line
    framing (thousands of entities, hundreds of KB per message every few ms); this splits
    on raw bytes and yields only the last complete message in each read, so a slow consumer
    stays current instead of falling ever further behind.
    """
    buffer = bytearray()
    while chunk := stream.read1(chunk_bytes):
        searched = max(0, len(buffer) - len(_TOP_LEVEL_HEADER) + 1)
        buffer += chunk
        end = buffer.rfind(_TOP_LEVEL_HEADER, searched)
        if end < 0:
            if len(buffer) > max_message_bytes:
                raise RuntimeError(f"Gazebo message exceeded {max_message_bytes} bytes")
            continue
        start = buffer.rfind(_TOP_LEVEL_HEADER, 0, end) + 1  # 0 for the buffer's first message
        text = buffer[start:end + 1].decode()
        del buffer[:end + 1]
        yield text


# Brace matching skips straight between the only characters that matter: braces and quotes
# outside strings, escapes and the closing quote inside them.  A per-character Python loop
# cost ~2 ms per airframe-contact message, which floods at hundreds of Hz on the ground.
_OUTSIDE_STRING = re.compile(r'["{}]')
_INSIDE_STRING = re.compile(r'\\.|"', re.DOTALL)


def _braced(text: str, label: str, *, top_level: bool = False) -> Iterator[str]:
    """Extract protobuf-text blocks for ``label`` while respecting quoted strings."""
    # The CLI indents nested fields and never indents the top-level fields.
    start_of_field = "^" if top_level else r"^\s*"
    for match in re.finditer(rf"{start_of_field}{re.escape(label)}[ \t]*\{{", text, re.MULTILINE):
        start = position = match.end()
        depth = 1
        while depth and (token := _OUTSIDE_STRING.search(text, position)) is not None:
            position = token.end()
            if token.group() == "{":
                depth += 1
            elif token.group() == "}":
                depth -= 1
            else:
                while (inner := _INSIDE_STRING.search(text, position)) is not None:
                    position = inner.end()
                    if inner.group() == '"':
                        break
                else:
                    break  # unterminated string: the block never closes
        if depth == 0:
            yield text[start:position - 1]


def _scalar(block: str, field: str) -> float | None:
    """First numeric value of ``field`` in a protobuf-text block, or None when omitted."""
    match = re.search(rf"\b{re.escape(field)}\s*:\s*({_NUMBER})", block)
    return None if match is None else float(match.group(1))


def _stamp_s(block: str) -> float:
    sec, nsec = _scalar(block, "sec"), _scalar(block, "nsec")
    return (sec or 0.0) + (nsec or 0.0) * 1e-9


def sim_time_s(text: str) -> float | None:
    """Simulation time of a world-statistics message; omitted ``sec``/``nsec`` fields are zero."""
    block = next(_braced(text, "sim_time"), None)
    return None if block is None else _stamp_s(block)


def header_stamp_s(text: str) -> float | None:
    """Gazebo message's top-level header stamp; never use an entity's nested stamp."""
    header = next(_braced(text, "header", top_level=True), None)
    stamp = next(_braced(header, "stamp"), None) if header is not None else None
    return None if stamp is None else _stamp_s(stamp)


def _string_field(block: str, field: str) -> str | None:
    match = re.search(rf'^\s*{re.escape(field)}:\s*("(?:[^"\\]|\\.)*")', block, re.MULTILINE)
    if match is None:
        return None
    literal = match[1]
    if "\\" not in literal:
        return literal[1:-1]
    try:
        return json.loads(literal)
    except json.JSONDecodeError:
        # Protobuf text can spell UTF-8 bytes using octal escapes.
        return ast.literal_eval("b" + literal).decode("utf-8")


def _vector(block: str, fields: str) -> tuple[float, ...]:
    return tuple(_scalar(block, field) or 0.0 for field in fields)


def pose_entries(text: str, *, names: set[str] | frozenset[str] | None = None
                 ) -> dict[str, tuple[float, ...]]:
    """Named poses in a ``gz.msgs.Pose_V`` echo, as (x, y, z, qx, qy, qz, qw)."""
    entries = {}
    for pose in _braced(text, "pose", top_level=True):
        name = _string_field(pose, "name")
        if name is None or (names is not None and name not in names) or name in entries:
            continue
        position = next(_braced(pose, "position"), "")
        orientation = next(_braced(pose, "orientation"), None)
        location = _vector(position, "xyz")
        rotation = (0.0, 0.0, 0.0, 1.0) if orientation is None else _vector(orientation, "xyzw")
        entries[name] = location + rotation
        if names is not None and len(entries) == len(names):
            break
    return entries


def contact_entries(text: str) -> Iterator[tuple[str, tuple[float, ...]]]:
    """Other collision and contact points for each monitored collision in a Contacts echo."""
    for contact in _braced(text, "contact", top_level=True):
        # Gazebo Physics writes the monitored collision as collision1 (ContactSensorData).
        other = next(_braced(contact, "collision2"), None)
        if other is None:
            raise ValueError("Gazebo contact has no other collision")
        name = _string_field(other, "name")
        if not name:
            entity_id = _scalar(other, "id")
            name = f"id:{int(entity_id)}" if entity_id is not None else "unknown"
        for position in _braced(contact, "position"):
            yield name, _vector(position, "xyz")


@dataclass(frozen=True, slots=True)
class GzBindings:
    node: Any
    pose: Any
    boolean: Any
    pose_vector: Any | None = None


def load_gz_bindings(*, include_pose_vector: bool = False) -> GzBindings:
    """Load Gazebo bindings lazily so pure motion code works without Gazebo installed."""
    try:
        from gz.msgs10.boolean_pb2 import Boolean

        pose_vector = None
        if include_pose_vector:
            # Import the vector descriptor before Pose so protobuf registers its nested type.
            from gz.msgs10.pose_v_pb2 import Pose_V

            pose_vector = Pose_V
        from gz.msgs10.pose_pb2 import Pose
        from gz.transport13 import Node
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Gazebo Python bindings are unavailable; install python3-gz-transport13 and "
            "python3-gz-msgs10"
        ) from exc
    return GzBindings(Node, Pose, Boolean, pose_vector)


class _SimClock:
    """Gazebo simulation time from world statistics, extrapolated between messages.

    Statistics are read from a ``gz topic -e`` subprocess rather than an in-process subscription:
    a Python transport callback in this process starves the thread that delivers set_pose service
    replies, so requests time out. A pipe reader thread releases the GIL while it waits.
    Extrapolation uses the rate measured between consecutive messages (Δsim/Δwall); the
    message's own ``real_time_factor`` is wrong under lockstep and is ignored.
    """

    def __init__(self, topic: str = "/world/horus_indoor/stats") -> None:
        self.topic = topic
        self._sample: tuple[float, float, float] | None = None  # sim_s, wall_s, measured rate
        self._lock = threading.Lock()
        self._process = subprocess.Popen(
            # stdbuf: the gz CLI block-buffers when piped, which would deliver the clock in bursts.
            ["stdbuf", "-oL", "gz", "topic", "-e", "-t", topic],
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self._process.stdout is not None
        for text, _truncated in topic_messages(self._process.stdout):
            self._parse(text)

    def _parse(self, text: str, wall_seconds: float | None = None) -> None:
        sim_seconds = sim_time_s(text)
        if sim_seconds is None:
            return
        now = time.monotonic() if wall_seconds is None else wall_seconds
        with self._lock:
            previous = self._sample
            rate = 0.0 if previous is None else previous[2]
            # Messages delivered in a burst carry no timing information: keep the last rate.
            if previous is not None and now - previous[1] >= 0.05 and sim_seconds >= previous[0]:
                rate = (sim_seconds - previous[0]) / (now - previous[1])
            self._sample = (sim_seconds, now, rate)

    def close(self) -> None:
        self._process.terminate()

    def wait_ready(
        self, timeout_s: float = 30.0, stop_event: threading.Event | None = None,
        keep_waiting: Callable[[float], bool] | None = None,
    ) -> None:
        """Block until the first statistics message arrives.

        ``keep_waiting(elapsed_s)`` is consulted once ``timeout_s`` elapses; returning True
        extends the wait by another ``timeout_s``. Callers use it when the lockstep world
        legitimately cannot run yet (no flight client connected), where a fatal timeout would
        stop a simulation that is merely idle. A dead ``gz topic`` reader stays fatal.
        """
        started = time.monotonic()
        deadline = started + timeout_s
        while self() is None:
            if stop_event is not None and stop_event.is_set():
                return
            if self._process.poll() is not None:
                raise RuntimeError(f"no Gazebo world statistics received on {self.topic}")
            if time.monotonic() > deadline:
                elapsed = time.monotonic() - started
                if keep_waiting is None or not keep_waiting(elapsed):
                    raise RuntimeError(f"no Gazebo world statistics received on {self.topic}")
                deadline = time.monotonic() + timeout_s
            time.sleep(0.05)

    def __call__(self) -> float | None:
        with self._lock:
            sample = self._sample
        if sample is None:
            return None
        sim_seconds, wall_seconds, rtf = sample
        # Extrapolate at most one second past the last message so a paused world stays paused.
        return sim_seconds + min(time.monotonic() - wall_seconds, 1.0) * rtf
