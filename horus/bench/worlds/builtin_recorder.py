"""Record built-in MuJoCo Test world truth as the bench's JSONL contract.

The built-in world exposes ``/state.json`` beside its spectator camera because it has no Gazebo
transport. This recorder is the same shape as ``sim/scripts/bench_recorder.py``: it writes the
simulation clock, actor/drone poses, airframe contacts and a liveness heartbeat until stopped.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import quote
from urllib.request import urlopen

POSE_INTERVAL_S = 0.1
ALIVE_INTERVAL_S = 1.0
CONTACT_WINDOW_S = 1.0
CONTACT_RADIUS_M = 1.0


def _wall_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(stream: TextIO, **record: object) -> None:
    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def _same_contact(previous: tuple[float, str, tuple[float, ...]], sim_s: float,
                  name: str, position: tuple[float, ...]) -> bool:
    return (previous[1] == name and sim_s - previous[0] <= CONTACT_WINDOW_S
            and sum((a - b) ** 2 for a, b in zip(previous[2], position)) <= CONTACT_RADIUS_M ** 2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="horus-bench-builtin-recorder")
    parser.add_argument("--state-url", required=True, help="Base URL of the built-in world state endpoint.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--names", default="horus_iris,pitch_link")
    args = parser.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    names = [name.strip() for name in args.names.split(",") if name.strip()]
    query = "?names=" + quote(",".join(names))
    stop = False

    def _stop(*_: object) -> None:
        nonlocal stop
        stop = True

    for signal_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, signal_name, None)
        if sig is not None:
            signal.signal(sig, _stop)

    recent: deque[tuple[float, str, tuple[float, ...]]] = deque()
    last_pose_s = -1.0
    last_alive = 0.0
    failures = 0
    with (out / "clock.jsonl").open("w", encoding="utf-8", buffering=1) as clock_log, \
            (out / "groundtruth.jsonl").open("w", encoding="utf-8", buffering=1) as pose_log, \
            (out / "contacts.jsonl").open("w", encoding="utf-8", buffering=1) as contact_log, \
            (out / "recorder_alive.jsonl").open("w", encoding="utf-8", buffering=1) as alive_log:
        while not stop:
            try:
                with urlopen(args.state_url.rstrip("/") + "/state.json" + query, timeout=2) as reply:
                    state = json.load(reply)
                failures = 0
            except Exception:
                failures += 1
                if failures >= 30:
                    print("built-in world state endpoint stopped responding", file=sys.stderr)
                    return 1
                time.sleep(0.1)
                continue
            now = time.monotonic()
            wall = _wall_utc()
            sim_s = state.get("sim_s")
            if not isinstance(sim_s, (int, float)) or not sim_s >= 0:
                time.sleep(0.1)
                continue
            _write(clock_log, wall_utc=wall, sim_s=float(sim_s))
            poses = state.get("poses")
            if isinstance(poses, dict) and sim_s - last_pose_s >= POSE_INTERVAL_S / 2:
                if poses:
                    _write(pose_log, sim_s=float(sim_s), poses=poses)
                    last_pose_s = float(sim_s)
            if now - last_alive >= ALIVE_INTERVAL_S:
                _write(alive_log, wall_utc=wall)
                last_alive = now
            while recent and sim_s - recent[0][0] > CONTACT_WINDOW_S:
                recent.popleft()
            contacts = state.get("contacts")
            for contact in contacts if isinstance(contacts, list) else []:
                name = contact.get("other_collision")
                position = contact.get("position")
                if not isinstance(name, str) or not isinstance(position, list) or len(position) != 3:
                    continue
                point = tuple(float(value) for value in position)
                if any(_same_contact(previous, float(sim_s), name, point) for previous in recent):
                    continue
                _write(contact_log, sim_s=float(sim_s), wall_utc=wall, other_collision=name,
                       position=list(point))
                recent.append((float(sim_s), name, point))
            time.sleep(0.1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
