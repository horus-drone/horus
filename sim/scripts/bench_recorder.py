#!/usr/bin/env python3
"""Record the Test world's simulation clock, poses, and airframe contacts as JSONL."""
from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.gz_sim import contact_entries, header_stamp_s, load_gz_bindings, pose_entries, sim_time_s, topic_messages

CONTACT_TOPIC = "/horus/airframe/contact"
CAMERA_CHAIN = ("horus_iris", "iris_with_gimbal", "gimbal", "pitch_link")
POSE_INTERVAL_S = 0.1
# The full world pose stream carries every entity (about 3,260 on a generated city) every
# few milliseconds. A ``gz topic -e`` text echo of it costs a whole core and falls seconds
# behind, so the recorder subscribes in-process to binary messages, rate-limited by the
# transport before decoding; 20 per wall second keeps samples 0.05 sim s apart at RTF 1.
FULL_POSE_RATE_HZ = 20


def _wall_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(stream: TextIO, **record: object) -> None:
    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def _compose(parent: tuple[float, ...], child: tuple[float, ...]) -> tuple[float, ...]:
    px, py, pz, a, b, c, d = parent
    x, y, z, i, j, k, w = child
    # Rotate the child offset by the parent quaternion before adding the parent offset.
    tx, ty, tz = 2 * (b * z - c * y), 2 * (c * x - a * z), 2 * (a * y - b * x)
    return (
        px + x + d * tx + b * tz - c * ty,
        py + y + d * ty + c * tx - a * tz,
        pz + z + d * tz + a * ty - b * tx,
        d * i + a * w + b * k - c * j,
        d * j - a * k + b * w + c * i,
        d * k + a * j - b * i + c * w,
        d * w - a * i - b * j - c * k,
    )


class _Recorder:
    def __init__(self, directory: Path, names: frozenset[str], stack: ExitStack) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._clock_log, self._pose_log, self._contact_log, self._alive_log = (
            stack.enter_context((directory / f"{name}.jsonl").open("w", encoding="utf-8", buffering=1))
            for name in ("clock", "groundtruth", "contacts", "recorder_alive")
        )
        self._names = names
        self._lookup_names = names.union(CAMERA_CHAIN) if CAMERA_CHAIN[-1] in names else names
        self.static_names = names.difference(CAMERA_CHAIN)
        self._last_clock = self._last_pose = -math.inf
        self._last_pose_sim = -math.inf
        # The auxiliary pose reader replaces this whole tuple, never mutating its dict.
        self._full_pose: tuple[float, dict[str, tuple[float, ...]]] = (-math.inf, {})
        self._contacts: deque[tuple[float, str, tuple[float, ...]]] = deque()

    def clock(self, text: str, wall_utc: str) -> None:
        sim_s = sim_time_s(text)
        if sim_s is not None:
            _write(self._clock_log, wall_utc=wall_utc, sim_s=sim_s)
            self._last_clock = time.monotonic()

    def full_pose(self, message: Any) -> None:
        """Store a binary ``gz.msgs.Pose_V``'s static-name poses with its header stamp."""
        if message.HasField("header"):
            stamp = message.header.stamp
            self._full_pose = (stamp.sec + stamp.nsec * 1e-9,
                               _pose_v_entries(message, self.static_names))

    def dynamic_pose(self, text: str, _wall_utc: str) -> None:
        sim_s = header_stamp_s(text)
        if sim_s is None or abs(sim_s - self._last_pose_sim) < POSE_INTERVAL_S - 1e-9:
            return
        poses = pose_entries(text, names=self._lookup_names)
        full_stamp, full_poses = self._full_pose
        if abs(sim_s - full_stamp) <= POSE_INTERVAL_S:
            for name in self.static_names - poses.keys():
                if name in full_poses:
                    poses[name] = full_poses[name]

        camera = CAMERA_CHAIN[-1]
        if camera in self._names:
            # SceneBroadcaster publishes parent-relative poses even on dynamic_pose/info.
            if all(name in poses for name in CAMERA_CHAIN):
                world_pose = poses[CAMERA_CHAIN[0]]
                for name in CAMERA_CHAIN[1:]:
                    world_pose = _compose(world_pose, poses[name])
                poses[camera] = world_pose
            else:
                poses.pop(camera, None)
        selected = {name: pose for name, pose in poses.items() if name in self._names}
        if selected:
            _write(self._pose_log, sim_s=sim_s, poses=selected)
            self._last_pose_sim = sim_s
            if self._names <= selected.keys():
                self._last_pose = time.monotonic()

    def contacts(self, text: str, wall_utc: str) -> None:
        sim_s = header_stamp_s(text)
        if sim_s is None:
            raise ValueError("Gazebo Contacts message lacked a simulation timestamp")
        if self._contacts and self._contacts[-1][0] > sim_s:
            self._contacts.clear()
        while self._contacts and sim_s - self._contacts[0][0] > 1.0:
            self._contacts.popleft()
        for collision, position in contact_entries(text):
            if any(name == collision and math.dist(position, recorded) <= 1.0
                   for _, name, recorded in self._contacts):
                continue
            _write(self._contact_log, sim_s=sim_s, wall_utc=wall_utc,
                   other_collision=collision, position=position)
            self._contacts.append((sim_s, collision, position))

    def alive(self, now: float) -> None:
        if now - min(self._last_clock, self._last_pose) < 2.0:
            _write(self._alive_log, wall_utc=_wall_utc())


def _pose_v_entries(message: Any, names: frozenset[str]) -> dict[str, tuple[float, ...]]:
    """Named poses of a binary ``gz.msgs.Pose_V``, as (x, y, z, qx, qy, qz, qw)."""
    entries: dict[str, tuple[float, ...]] = {}
    for pose in message.pose:
        if pose.name not in names or pose.name in entries:
            continue
        p = pose.position
        if pose.HasField("orientation"):
            q = pose.orientation
            rotation = (q.x, q.y, q.z, q.w)
        else:
            rotation = (0.0, 0.0, 0.0, 1.0)
        entries[pose.name] = (p.x, p.y, p.z) + rotation
        if len(entries) == len(names):
            break
    return entries


def _subscribe_full_pose(topic: str, recorder: _Recorder, errors: list[str],
                         stop: threading.Event, stack: ExitStack) -> None:
    bindings = load_gz_bindings(include_pose_vector=True)
    from gz.transport13 import SubscribeOptions

    options = SubscribeOptions()
    options.msgs_per_sec = FULL_POSE_RATE_HZ
    node = bindings.node()

    def receive(message: Any) -> None:
        if stop.is_set():
            return
        # The bindings print and swallow callback exceptions: fail the recording instead.
        try:
            recorder.full_pose(message)
        except Exception as exc:
            errors.append(f"{topic}: {exc}")
            stop.set()

    if not node.subscribe(bindings.pose_vector, topic, receive, options):
        raise RuntimeError(f"cannot subscribe to {topic}")
    stack.callback(node.unsubscribe, topic)


def _stop_reader(process: subprocess.Popen[str], thread: threading.Thread) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    thread.join()
    assert process.stdout is not None
    process.stdout.close()


def _record(world: str, out: Path, names: frozenset[str], duration: float | None,
            stop_requested: Callable[[], bool]) -> int:
    stop = threading.Event()
    errors: list[str] = []
    with ExitStack() as stack:
        recorder = _Recorder(out, names, stack)
        prefix = f"/world/{world}"
        topics = [(f"{prefix}/stats", recorder.clock),
                  (f"{prefix}/dynamic_pose/info", recorder.dynamic_pose),
                  (CONTACT_TOPIC, recorder.contacts)]
        if recorder.static_names:
            # Bench vehicles and props can be static models moved through set_pose, so
            # the full stream is needed continuously, not just for an initial position.
            _subscribe_full_pose(f"{prefix}/pose/info", recorder, errors, stop, stack)

        def read_topic(topic: str, process: subprocess.Popen[str],
                       handle: Callable[[str, str], None]) -> None:
            assert process.stdout is not None
            try:
                for text, truncated in topic_messages(process.stdout):
                    if stop.is_set():
                        return
                    if truncated:
                        raise RuntimeError("Gazebo message exceeded the recorder's size limit")
                    handle(text, _wall_utc() if topic in (f"{prefix}/stats", CONTACT_TOPIC) else "")
                if not stop.is_set():
                    raise RuntimeError("Gazebo echo ended unexpectedly")
            except Exception as exc:
                errors.append(f"{topic}: {exc}")
                stop.set()

        for topic, handle in topics:
            process = subprocess.Popen(
                ["stdbuf", "-oL", "gz", "topic", "-e", "-t", topic],
                stdout=subprocess.PIPE, text=True, bufsize=1,
            )
            thread = threading.Thread(target=read_topic, args=(topic, process, handle), daemon=True)
            thread.start()
            stack.callback(_stop_reader, process, thread)

        deadline = time.monotonic() + duration if duration is not None else math.inf
        contact_publisher = False
        try:
            while not (stop.is_set() or stop_requested()) and (remaining := deadline - time.monotonic()) > 0:
                if not contact_publisher:
                    # Echo waits silently on nonexistent topics. Never certify a contact-free
                    # interval before discovering a real publisher for this sensor. `gz topic -i`
                    # waits about 2 s for discovery before it prints anything.
                    try:
                        info = subprocess.run(
                            ["gz", "topic", "-i", "-t", CONTACT_TOPIC], capture_output=True,
                            text=True, timeout=min(5.0, remaining), check=False,
                        )
                        contact_publisher = info.returncode == 0 and "gz.msgs.Contacts" in info.stdout
                    except subprocess.TimeoutExpired:
                        pass
                now = time.monotonic()
                if contact_publisher and now < deadline and not (stop.is_set() or stop_requested()):
                    recorder.alive(now)
                stop.wait(max(0.0, min(1.0, deadline - now)))
        finally:
            stop.set()

    for error in errors:
        print(f"bench_recorder: {error}", file=sys.stderr)
    return int(bool(errors))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--names", required=True, help="comma-separated Gazebo pose names")
    parser.add_argument("--duration", type=float, help="wall seconds (otherwise until stopped)")
    args = parser.parse_args(argv)
    names = frozenset(name.strip() for name in args.names.split(","))
    if "" in names:
        parser.error("--names must contain nonempty comma-separated names")
    if args.duration is not None and not (math.isfinite(args.duration) and args.duration > 0):
        parser.error("--duration must be finite and positive")

    stopping = False

    def request_stop(*_: object) -> None:
        nonlocal stopping
        stopping = True

    previous = {sig: signal.signal(sig, request_stop)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return _record(args.world, args.out, names, args.duration, lambda: stopping)
    except (OSError, ValueError) as exc:
        print(f"bench_recorder: {exc}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
