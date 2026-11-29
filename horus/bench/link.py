"""Loopback netem options and passive link measurements for HORUS-Bench."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import aclosing
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from horus import mcp_client

if TYPE_CHECKING:
    from horus.bench.spec import Impairment


def _percent(value: float) -> str:
    return f"{Decimal(str(value)).normalize():f}%"


def netem_args(imp: Impairment, port: int) -> list[str]:
    """Build the argv following ``horus-netem``; scheduled cuts are separate calls."""
    args = ["port-up", str(port), "--up", f"{imp.up_ms}ms", "--down", f"{imp.down_ms}ms"]
    if imp.loss_pct is not None:
        args.extend(("--loss", _percent(imp.loss_pct)))
    elif imp.gemodel is not None:
        args.append("--gemodel")
        args.extend(_percent(value) for value in imp.gemodel)
    if imp.seed is not None:
        args.extend(("--seed", str(imp.seed)))
    return args


def _events(path: Path) -> Iterator[tuple[datetime, dict[str, Any]]]:
    try:
        stream = path.open(encoding="utf-8")
    except FileNotFoundError:
        return
    with stream:
        for line in stream:
            try:
                event = json.loads(line)
                timestamp = event["timestamp"]
                if timestamp.endswith("Z"):  # Python 3.10 fromisoformat requires an explicit offset.
                    timestamp = timestamp[:-1] + "+00:00"
                stamp = datetime.fromisoformat(timestamp)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
            if stamp.utcoffset() is not None:
                yield stamp, event


def _scope(event: dict[str, Any]) -> tuple[str, str | None]:
    role, agent = event.get("role"), event.get("agent")
    return role if isinstance(role, str) and role else "main", agent if isinstance(agent, str) else None


def one_way_delays_ms(commander_events: Path, board_events: Path) -> list[float]:
    """Return board-start minus AI-pilot tool-use time for unambiguous pairs.

    The Drone board doesn't log an OMP tool-use ID. Match by tool, role/helper
    path, and supplied arguments (the board may add defaults). A known tool
    result closes the window for its call, including errors after link cuts.
    Unmatched or overlapping calls and causally reversed timestamps are not
    link measurements. Board rows are appended at completion, not start.
    """
    calls: dict[tuple[tuple[str, str | None], str], list[tuple[datetime, dict[str, Any]]]] = defaultdict(list)
    results: dict[tuple[tuple[str, str | None], str], datetime] = {}
    for stamp, event in _events(commander_events):
        scope = _scope(event)
        if event.get("kind") == "tool_use" and isinstance(event.get("tool"), str):
            arguments = event.get("args", {})
            if isinstance(arguments, dict) and arguments.get("passive") is not True:
                calls[scope, event["tool"]].append((stamp, event))
        elif event.get("kind") == "tool_result" and isinstance(event.get("tool_use_id"), str):
            results[scope, event["tool_use_id"]] = stamp

    delays = []
    for stamp, event in sorted(_events(board_events), key=lambda row: row[0]):
        scope = _scope(event)
        tool = event.get("tool")
        if not isinstance(tool, str):
            continue
        candidates = calls.get((scope, tool))
        if not candidates:
            continue
        arguments = event.get("args", {})
        if not isinstance(arguments, dict):
            continue
        arguments = arguments.get("named", arguments)
        if not isinstance(arguments, dict) or arguments.get("passive") is True:
            continue
        board_id = event.get("tool_use_id")
        matches = []
        for index, (sent, call) in enumerate(candidates):
            call_id = call.get("tool_use_id")
            end = results.get((scope, call_id)) if isinstance(call_id, str) else None
            if sent > stamp or (end is not None and stamp > end):
                continue
            if board_id is not None and call_id != board_id:
                continue
            if all(key in arguments and arguments[key] == value for key, value in call.get("args", {}).items()):
                matches.append(index)
        # Don't let a later retry inherit a delay from any ambiguous earlier call.
        if len(matches) == 1:
            delays.append((stamp - candidates[matches[0]][0]).total_seconds() * 1000)
        for index in reversed(matches):
            candidates.pop(index)
    return delays


async def _sample_rtt(session: Any) -> float:
    started = time.monotonic()
    result = await session.call_tool("get_state", {"passive": True})
    elapsed = time.monotonic() - started
    mcp_client.raise_for_error(result, "get_state")
    return elapsed


async def _warm_samples(session: Any, interval_s: float) -> AsyncIterator[float]:
    """Passive round trips on ``session``, one at a time, starting ``interval_s`` apart when the
    round trip is shorter. The first call on a new session also pays connection setup (four shaped
    round trips in the H1 check), so it is made but not reported. Overlapping calls would measure
    queueing on the session, not the link."""
    await _sample_rtt(session)
    while True:
        began = time.monotonic()
        yield await _sample_rtt(session)
        await asyncio.sleep(max(0.0, interval_s - (time.monotonic() - began)))


async def _probe(url: str, token: str, n: int, interval_s: float) -> list[float]:
    async with mcp_client.open_session(url, token) as session, aclosing(_warm_samples(session, interval_s)) as samples:
        return [await anext(samples) for _ in range(n)]


def probe_rtt(url: str, token: str | None, n: int, interval_s: float = 5.0) -> list[float]:
    """Measure passive ``get_state`` round trips in wall-clock seconds, in order."""
    if n < 1 or interval_s < 0 or not math.isfinite(interval_s):
        raise ValueError("probe count must be positive and interval must be finite and non-negative")
    token = token or os.environ.get("HORUS_MCP_TOKEN")
    if not token:
        raise ValueError("set HORUS_MCP_TOKEN to the Drone board's bearer token")
    return asyncio.run(_probe(url, token, n, interval_s))


async def record_rtt(url: str, token: str, record: Callable[[float], None], interval_s: float = 5.0) -> None:
    """Record passive round trips until cancelled. A probe crossing a cut may lose its MCP session:
    it writes no row, and the next attempt opens a new session after ``interval_s``."""
    while True:
        try:
            async with mcp_client.open_session(url, token) as session:
                async for rtt in _warm_samples(session, interval_s):
                    record(rtt)
        except Exception:
            await asyncio.sleep(interval_s)


def main_probe(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="horus-bench link-probe", description="Measure passive MCP round trips.")
    parser.add_argument("--n", type=int, default=5, help="number of probes (default: 5)")
    parser.add_argument("--url", default=os.environ.get("HORUS_MCP_URL", mcp_client.DEFAULT_MCP_URL))
    parser.add_argument("--interval-s", type=float, default=5.0, help="wall seconds between probes (default: 5)")
    args = parser.parse_args(argv)
    token = os.environ.get("HORUS_MCP_TOKEN")
    try:
        samples = probe_rtt(args.url, token, args.n, args.interval_s)
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        if token:
            message = message.replace(token, "[REDACTED]")
        print(f"horus-bench link-probe: {message}", file=sys.stderr)
        return 1
    print(f"RTT p50: {statistics.median(samples):.3f} s ({len(samples)} probes)")
    return 0
