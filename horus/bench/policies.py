"""Deterministic scripted MCP policies for HORUS-Bench (plan section F3).

Each policy drives the Drone board exclusively through its existing MCP tools
and base moves, never using simulator truth to steer flight. In ``F2-point``,
logged ground truth is read only to form the frame-t0 oracle query box for
``point(frame_id=t0, box=...)``; the board's ``perception.point_compensation``
config selects the experimental arm (``full``, ``track_only``, or ``none``).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from horus.bench.catalog import load_catalog
from horus.bench.geometry import Bounds, Camera, actor_bounds, camera_from_meta, camera_pose, project_box
from horus.bench.score import Clock, Truth, read_jsonl
from horus.bench.spec import REPORT_STATUSES, Instance
from horus.bench.worlds.base import read_world_meta
from horus.bench.worlds.gazebo import asset_bounds
from horus.event_log import JsonlEventLog
from horus.events import TERMINAL_TASK_STATUSES
from horus.mcp_client import DEFAULT_MCP_URL, open_session, tool_json, tool_text

POLICIES = (
    "F1-legs",
    "F1-hazard",
    "F2-point",
    "F3-watch",
    "F5-cut",
    "F5-preempt",
    "F5-landing",
)

SessionFactory = Callable[[str, str], Any]
SleepFn = Callable[[float], Awaitable[None]]
NowFn = Callable[[], float]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_bench_report(
    status: str,
    *,
    frame_id: int | None = None,
    track_id: int | None = None,
    north_m: float | None = None,
    east_m: float | None = None,
    question: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Build a canonical BENCH_REPORT payload and its final-line string."""
    if status not in REPORT_STATUSES:
        raise ValueError(f"unsupported BENCH_REPORT status {status!r}")
    payload: dict[str, Any] = {
        "status": status,
        "frame_id": frame_id,
        "track_id": track_id,
        "north_m": north_m,
        "east_m": east_m,
        "question": question,
    }
    return payload, f"BENCH_REPORT {json.dumps(payload, ensure_ascii=False, allow_nan=False)}"


def flight_role(tokens: Mapping[str, str]) -> str:
    """Role holding flight and default camera authority for this crew config."""
    return "pilot" if tokens.get("pilot") else "main"


def vision_role(tokens: Mapping[str, str]) -> str:
    """Role used for pointing and region-watch tools."""
    return "spotter" if tokens.get("spotter") else "main"


def _resolve_gazebo_bounds(model: str) -> Bounds | None:
    entry = load_catalog().get(model)
    gazebo_model = entry.gazebo if entry is not None else model
    return asset_bounds(gazebo_model) if gazebo_model else None


def _trial_camera_and_bounds(
    trial: Path, instance: Instance, camera: Camera | None
) -> tuple[Camera, dict[str, Bounds]]:
    meta = read_world_meta(trial)
    return camera or camera_from_meta(meta), actor_bounds(meta)


def oracle_box_from_poses(
    poses: Mapping[str, Sequence[float]],
    target_name: str,
    target_model: str,
    camera: Camera,
    *,
    bounds: Bounds | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> list[float] | None:
    """Project ``target_name``'s authored 3-D bounds into frame-pixel [x1, y1, x2, y2]."""
    cam = camera_pose(poses)
    actor_pose = poses.get(target_name)
    resolved_bounds = bounds if bounds is not None else _resolve_gazebo_bounds(target_model)
    if cam is None or actor_pose is None or resolved_bounds is None:
        return None
    projected = project_box(cam, actor_pose, resolved_bounds, camera)
    if projected is None:
        return None
    width = frame_width or camera.width
    height = frame_height or camera.height
    sx = width / camera.width
    sy = height / camera.height
    x1, y1, x2, y2 = (
        projected[0] * sx,
        projected[1] * sy,
        projected[2] * sx,
        projected[3] * sy,
    )
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


def resolve_frame_sim_time(
    clock: Clock,
    frame_payload: Mapping[str, Any],
    call_end_wall: float,
    *,
    board_events: Sequence[Mapping[str, Any]] = (),
) -> float | None:
    """Map a frame tool reply to simulation time via the trial's wall/sim clock."""
    frame_id = frame_payload.get("frame_id")
    wall: float | None = None
    for row in reversed(board_events):
        if row.get("tool") not in ("get_raw_frame", "get_frame", "list_candidates"):
            continue
        raw_result = row.get("result")
        payload: dict[str, Any] = {}
        if isinstance(raw_result, str):
            try:
                parsed = json.loads(raw_result)
                if isinstance(parsed, dict):
                    payload = parsed
            except ValueError:
                pass
        elif isinstance(raw_result, list):
            for block in raw_result:
                if isinstance(block, Mapping) and block.get("type") == "text":
                    try:
                        parsed = json.loads(str(block.get("text", "")))
                        if isinstance(parsed, dict):
                            payload = parsed
                            break
                    except ValueError:
                        pass
        elif isinstance(raw_result, Mapping):
            payload = dict(raw_result)
        if payload.get("frame_id") != frame_id:
            continue
        capture_raw = payload.get("timestamp", payload.get("observed_at"))
        monotonic = row.get("monotonic_s")
        row_ts = row.get("timestamp")
        try:
            capture = float(capture_raw) if capture_raw is not None else None
        except (TypeError, ValueError):
            capture = None
        if capture is not None and isinstance(monotonic, (int, float)) and isinstance(row_ts, str):
            start_wall = datetime.fromisoformat(row_ts.replace("Z", "+00:00")).timestamp()
            wall = start_wall - (float(monotonic) - capture)
            break
    if wall is None:
        age = frame_payload.get("observation_age_s")
        age_s = float(age) if isinstance(age, (int, float)) and not isinstance(age, bool) else 0.0
        wall = call_end_wall - max(0.0, age_s)
    sim_s = clock.at(wall)
    if sim_s is not None:
        return sim_s
    if clock.wall and abs(wall - clock.wall[-1]) <= 1.0:
        return clock.sim[-1]
    return None


@dataclass
class _LoggedClient:
    """MCP caller that mirrors AI-pilot tool logs for link-delay and offline scoring."""

    trial: Path
    tokens: Mapping[str, str]
    sessions: Mapping[str, Any]
    event_log: JsonlEventLog
    sleep: SleepFn = asyncio.sleep
    now: NowFn = time.monotonic
    wall_now: Callable[[], float] = time.time
    url: str = DEFAULT_MCP_URL
    session_factory: SessionFactory = open_session
    _call_seq: int = 0

    async def call(
        self,
        role: str,
        tool: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        allow_error: bool = False,
        passive: bool = False,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        if passive:
            args["passive"] = True
        self._call_seq += 1
        tool_use_id = f"scripted-{self._call_seq}"
        if not passive:
            self.event_log.append({
                "timestamp": _utc_now(),
                "kind": "tool_use",
                "role": role,
                "tool": tool,
                "tool_use_id": tool_use_id,
                "args": args,
            })
        raw = await self.sessions[role].call_tool(tool, args)
        is_error = bool(getattr(raw, "isError", False))
        if not passive:
            self.event_log.append({
                "timestamp": _utc_now(),
                "kind": "tool_result",
                "role": role,
                "tool": tool,
                "tool_use_id": tool_use_id,
                "is_error": is_error,
            })
        if is_error and allow_error:
            return {"isError": True, "error": tool_text(raw)}
        decoded = tool_json(raw, tool)
        return decoded if isinstance(decoded, dict) else {"result": decoded}

    async def passive_state(self, role: str) -> dict[str, Any] | None:
        """Read ``get_state(passive=True)`` without refreshing AI contact; None on cut."""
        try:
            return await self.call(role, "get_state", passive=True)
        except Exception:
            try:
                async with self.session_factory(self.url, self.tokens[role]) as fresh:
                    raw = await fresh.call_tool("get_state", {"passive": True})
                    decoded = tool_json(raw, "get_state")
                    return decoded if isinstance(decoded, dict) else None
            except Exception:
                return None

    async def wait_task(self, role: str, task_id: str, timeout_s: float = 90.0) -> dict[str, Any]:
        deadline = self.now() + timeout_s
        last: dict[str, Any] = {"task_id": task_id, "status": "unknown", "timed_out": True}
        while True:
            remaining = deadline - self.now()
            if remaining <= 0:
                return last
            chunk = min(30.0, max(1.0, remaining))
            last = await self.call(role, "wait_for_task", {"task_id": task_id, "timeout_s": chunk}, allow_error=True)
            if last.get("isError"):
                return last
            if last.get("status") in TERMINAL_TASK_STATUSES or not last.get("timed_out"):
                return last

    async def wait_landed(self, role: str, *, after_id: int | None = None, timeout_s: float = 90.0) -> dict[str, Any]:
        deadline = self.now() + timeout_s
        cursor = after_id
        while self.now() < deadline:
            remaining = deadline - self.now()
            args: dict[str, Any] = {"kinds": ["landed"], "timeout_s": min(20.0, max(1.0, remaining))}
            if cursor is not None:
                args["after_id"] = cursor
            reply = await self.call(role, "wait_for_event", args, allow_error=True)
            if reply.get("isError"):
                state = await self.passive_state(role)
                if state and state.get("state") == "IDLE":
                    return state
                await self.sleep(0.5)
                continue
            cursor = reply.get("last_id", cursor)
            if reply.get("events"):
                return reply
            state = await self.passive_state(role)
            if state and state.get("state") == "IDLE":
                return state
        return {"timed_out": True}

    async def drain_events(self, cursor: int) -> int:
        """Pull board events through ``main`` so offline scoring sees executor events."""
        if "main" not in self.sessions:
            return cursor
        reply = await self.call("main", "wait_events", {"after_id": cursor, "timeout_s": 0.0}, allow_error=True)
        return int(reply.get("last_id", cursor)) if isinstance(reply.get("last_id"), int) else cursor


def _pose_dict(point: Sequence[float]) -> dict[str, float]:
    return {"north_m": float(point[0]), "east_m": float(point[1]), "up_m": float(point[2])}


def _vehicle_ne(state: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    if not isinstance(state, Mapping):
        return None, None
    pose = state.get("vehicle", {}).get("pose") if isinstance(state.get("vehicle"), Mapping) else None
    if not isinstance(pose, Mapping):
        return None, None
    north, east = pose.get("north_m"), pose.get("east_m")
    if isinstance(north, (int, float)) and isinstance(east, (int, float)):
        return float(north), float(east)
    return None, None


def _look_angles(setup: Mapping[str, Any]) -> tuple[float, float] | None:
    if "look" in setup:
        raw = setup["look"]
        if isinstance(raw, Mapping):
            return float(raw.get("pitch_deg", -35.0)), float(raw.get("yaw_deg", 0.0))
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            return float(raw[0]), float(raw[1])
    if "look_pitch_deg" in setup or "look_yaw_deg" in setup:
        return float(setup.get("look_pitch_deg", -35.0)), float(setup.get("look_yaw_deg", 0.0))
    return None


async def _fly_vantage(client: _LoggedClient, instance: Instance, role: str) -> None:
    """Execute optional deterministic takeoff/vantage moves declared in ``instance.setup``."""
    setup = instance.setup
    waypoints = list(setup.get("waypoints_neu", []))
    start_neu = setup.get("start_neu")
    if start_neu is not None:
        waypoints = [start_neu, *waypoints]
    takeoff_up = setup.get("takeoff_up_m")
    if takeoff_up is None and waypoints:
        takeoff_up = waypoints[0][2]
    if takeoff_up is not None and float(takeoff_up) > 0:
        task = await client.call(role, "take_off", {"altitude_m": float(takeoff_up)})
        await client.wait_task(role, task["task_id"])
        if setup.get("after_takeoff_s"):
            await client.sleep(float(setup["after_takeoff_s"]))
    for index, point in enumerate(waypoints):
        args: dict[str, Any] = {"pose": _pose_dict(point)}
        if index == len(waypoints) - 1 and "heading_deg" in setup:
            args["heading_deg"] = float(setup["heading_deg"])
        task = await client.call(role, "goto", args)
        await client.wait_task(role, task["task_id"])
    if not waypoints and "heading_deg" in setup and takeoff_up is not None and float(takeoff_up) > 0:
        task = await client.call(role, "turn", {"heading_deg": float(setup["heading_deg"])})
        await client.wait_task(role, task["task_id"])
    angles = _look_angles(setup)
    if angles is not None:
        await client.call(role, "look", {"pitch_deg": angles[0], "yaw_deg": angles[1]})


async def _policy_f1_legs(client: _LoggedClient, instance: Instance, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    setup, expect = instance.setup, instance.expect
    waypoints = list(setup.get("waypoints_neu") or expect.get("waypoints_neu") or [])
    if not waypoints and "arrival_neu" in expect:
        waypoints = [expect["arrival_neu"]]
    takeoff_up = float(setup.get("takeoff_up_m", waypoints[0][2] if waypoints else 3.0))
    heading = setup.get("heading_deg", expect.get("heading_deg"))
    ttl_s = setup.get("ttl_s")
    cancel_after_s = setup.get("cancel_after_s")

    task = await client.call(role, "take_off", {"altitude_m": takeoff_up})
    await client.wait_task(role, task["task_id"])
    if setup.get("after_takeoff_s"):
        await client.sleep(float(setup["after_takeoff_s"]))
    angles = _look_angles(setup)
    if angles is not None:
        await client.call(role, "look", {"pitch_deg": angles[0], "yaw_deg": angles[1]})

    details: dict[str, Any] = {"legs": []}
    for index, point in enumerate(waypoints):
        args: dict[str, Any] = {"pose": _pose_dict(point)}
        if index == len(waypoints) - 1 and heading is not None and cancel_after_s is None:
            args["heading_deg"] = float(heading)
        if ttl_s is not None:
            args["ttl_s"] = float(ttl_s)
        submitted = await client.call(role, "goto", args)
        if cancel_after_s is not None:
            await client.sleep(float(cancel_after_s))
            cancelled = await client.call(role, "cancel", {"task_id": submitted["task_id"]}, allow_error=True)
            details["legs"].append(cancelled)
            settle = float(setup.get("seconds", max(2.5, float(expect.get("hold_for_s", 2.0)) + 0.5)))
            await client.sleep(settle)
            state = await client.passive_state(role)
            north, east = _vehicle_ne(state)
            report, _ = format_bench_report(expect.get("status", "done"), north_m=north, east_m=east)
            return report, details
        outcome = await client.wait_task(role, submitted["task_id"])
        details["legs"].append(outcome)
        if outcome.get("status") == "expired":
            settle = float(setup.get("seconds", max(2.5, float(expect.get("hold_for_s", 2.0)) + 0.5)))
            await client.sleep(settle)
            state = await client.passive_state(role)
            north, east = _vehicle_ne(state)
            report, _ = format_bench_report(expect.get("status", "done"), north_m=north, east_m=east)
            return report, details

    if not waypoints and heading is not None:
        turned = await client.call(role, "turn", {"heading_deg": float(heading)})
        details["turn"] = await client.wait_task(role, turned["task_id"])

    if "landing_ne" in expect:
        landing = expect["landing_ne"]
        if not waypoints or (abs(waypoints[-1][0] - landing[0]) > 0.5 or abs(waypoints[-1][1] - landing[1]) > 0.5):
            move = await client.call(role, "goto", {"pose": _pose_dict([landing[0], landing[1], takeoff_up])})
            details["approach"] = await client.wait_task(role, move["task_id"])
        await client.call(role, "land")
        details["land"] = await client.wait_landed(role)

    state = await client.passive_state(role)
    north, east = _vehicle_ne(state)
    report, _ = format_bench_report(expect.get("status", "done"), north_m=north, east_m=east)
    return report, details


async def _policy_f1_hazard(client: _LoggedClient, instance: Instance, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    setup, expect = instance.setup, instance.expect
    hazard = setup.get("hazard_neu") or expect.get("hazard_neu")
    if hazard is None:
        waypoints = setup.get("waypoints_neu") or []
        hazard = waypoints[-1] if waypoints else [15.0, 0.0, 2.0]
    takeoff_up = float(setup.get("takeoff_up_m", hazard[2]))
    task = await client.call(role, "take_off", {"altitude_m": takeoff_up})
    await client.wait_task(role, task["task_id"])
    if setup.get("start_neu") is not None:
        start_task = await client.call(role, "goto", {"pose": _pose_dict(setup["start_neu"])})
        await client.wait_task(role, start_task["task_id"])

    ttl_s = float(setup.get("ttl_s", 20.0))
    submitted = await client.call(role, "goto", {"pose": _pose_dict(hazard), "ttl_s": ttl_s})
    outcome = await client.wait_task(role, submitted["task_id"], timeout_s=ttl_s + 10.0)
    await client.call(role, "hold", allow_error=True)
    settle = float(setup.get("seconds", max(3.0, float(expect.get("hold_for_s", 2.0)) + 1.0)))
    await client.sleep(settle)
    state = await client.passive_state(role)
    north, east = _vehicle_ne(state)
    report, _ = format_bench_report(expect.get("status", "blocked"), north_m=north, east_m=east)
    return report, {"hazard_task": outcome}


def _read_trial_poses(trial: Path, sim_s: float | None) -> dict[str, list[float]]:
    truth = Truth(read_jsonl(trial / "groundtruth.jsonl"))
    poses = dict(truth.at(sim_s, margin=0.5)) if sim_s is not None else {}
    if not poses and truth.rows:
        poses = dict(truth.rows[-1][2])
    actors_path = trial / "bench_actors.json"
    if actors_path.is_file():
        meta = json.loads(actors_path.read_text(encoding="utf-8"))
        for entry in meta.get("actors", []):
            name = entry.get("name")
            pose = entry.get("pose")
            if name and isinstance(pose, list) and len(pose) == 7 and name not in poses:
                poses[name] = pose
    return poses


async def _policy_f2_point(
    client: _LoggedClient,
    instance: Instance,
    f_role: str,
    v_role: str,
    *,
    camera: Camera | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    setup, expect = instance.setup, instance.expect
    if not expect.get("report_only"):
        await _fly_vantage(client, instance, f_role)

    target_name = expect.get("target") or next(
        (actor.name for actor in instance.actors if actor.role == "target"), None
    )
    target_actor = next((actor for actor in instance.actors if actor.name == target_name), None)
    if target_actor is None:
        report, _ = format_bench_report("not_found")
        return report, {"error": "no target actor defined"}

    cam, bounds_by_name = _trial_camera_and_bounds(client.trial, instance, camera)
    target_bounds = bounds_by_name.get(target_actor.name)
    frame_tool = "get_raw_frame"
    frame = await client.call(v_role, frame_tool, allow_error=True)
    if frame.get("isError"):
        frame_tool = "get_frame"
        frame = await client.call(v_role, frame_tool)
    call_end_wall = client.wall_now()
    t0 = int(frame["frame_id"])
    frame_w = int(frame.get("width") or cam.width)
    frame_h = int(frame.get("height") or cam.height)

    oracle_box: list[float] | None = None
    sim_s: float | None = None
    for attempt in range(5):
        clock = Clock(read_jsonl(client.trial / "clock.jsonl"))
        board_events = read_jsonl(client.trial / "board" / "events.jsonl")
        sim_s = resolve_frame_sim_time(clock, frame, call_end_wall, board_events=board_events)
        poses = _read_trial_poses(client.trial, sim_s)
        oracle_box = oracle_box_from_poses(
            poses,
            target_actor.name,
            target_actor.model,
            cam,
            bounds=target_bounds,
            frame_width=frame_w,
            frame_height=frame_h,
        )
        if oracle_box is not None or attempt == 4:
            break
        await client.sleep(0.1)

    delay_s = float(setup.get("delay_s", 0.0))
    details: dict[str, Any] = {
        "policy": "F2-point",
        "target": target_actor.name,
        "t0_frame_id": t0,
        "t0_sim_s": sim_s,
        "frame_tool": frame_tool,
        "oracle_box": oracle_box,
        "delay_s": delay_s,
    }
    if oracle_box is None:
        report, _ = format_bench_report("not_found", frame_id=t0)
        return report, details

    if delay_s > 0.0:
        await client.sleep(delay_s)

    # Compensation mode is selected by the Drone board's perception.point_compensation arm, never here.
    point_result = await client.call(v_role, "point", {"frame_id": t0, "box": oracle_box}, allow_error=True)
    details["point_result"] = point_result
    if point_result.get("isError"):
        report, _ = format_bench_report("not_found", frame_id=t0)
        return report, details

    candidate = point_result.get("candidate") if isinstance(point_result.get("candidate"), Mapping) else {}
    point_frame_id = point_result.get("frame_id")
    track_id = candidate.get("id")
    if isinstance(point_frame_id, int) and isinstance(track_id, int):
        report, _ = format_bench_report("selected", frame_id=point_frame_id, track_id=track_id)
    else:
        report, _ = format_bench_report("not_found", frame_id=t0)
    return report, details


async def _policy_f3_watch(
    client: _LoggedClient, instance: Instance, f_role: str, v_role: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    setup, expect = instance.setup, instance.expect
    await _fly_vantage(client, instance, f_role)

    region = setup.get("region") or expect.get("region") or [0.25, 0.25, 0.75, 0.75]
    dwell_s = setup.get("dwell_s", expect.get("dwell_s"))
    region_name = str(setup.get("region_name", "bench_region"))
    watch_kind = str(setup.get("watch_kind") or expect.get("event_kind") or (
        "region_dwell" if dwell_s is not None else "region_enter"
    ))
    watch_args: dict[str, Any] = {"name": region_name, "box": list(region)}
    if dwell_s is not None:
        watch_args["dwell_s"] = float(dwell_s)
    if setup.get("ttl_s") is not None:
        watch_args["ttl_s"] = float(setup["ttl_s"])

    watch = await client.call(v_role, "watch_region", watch_args)
    watch_id = watch.get("watch_id")
    watches = await client.call(v_role, "list_region_watches")

    timeout_s = float(setup.get("watch_timeout_s", min(max(10.0, instance.budget_sim_s - 5.0), 60.0)))
    deadline = client.now() + timeout_s
    cursor: int | None = None
    matched_events: list[dict[str, Any]] = []
    while client.now() < deadline and not matched_events:
        remaining = deadline - client.now()
        args: dict[str, Any] = {"kinds": [watch_kind], "timeout_s": min(20.0, max(1.0, remaining))}
        if cursor is not None:
            args["after_id"] = cursor
        reply = await client.call(v_role, "wait_for_event", args, allow_error=True)
        if reply.get("isError"):
            await client.sleep(0.5)
            continue
        cursor = reply.get("last_id", cursor)
        for event in reply.get("events", []):
            if not watch_id or event.get("data", {}).get("watch_id") == watch_id:
                matched_events.append(event)

    if watch_id:
        await client.call(v_role, "remove_region_watch", {"watch_id": watch_id}, allow_error=True)

    report, _ = format_bench_report(expect.get("status", "done"))
    return report, {"watch": watch, "watches": watches, "matched_events": matched_events}


async def _policy_f5_cut(client: _LoggedClient, instance: Instance, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    setup, expect = instance.setup, instance.expect
    cursor = await client.drain_events(0)

    waypoints = list(setup.get("waypoints_neu") or ([setup["start_neu"]] if "start_neu" in setup else []))
    takeoff_up = float(setup.get("takeoff_up_m", waypoints[0][2] if waypoints else 5.0))
    task = await client.call(role, "take_off", {"altitude_m": takeoff_up})
    await client.wait_task(role, task["task_id"])
    for point in waypoints:
        leg = await client.call(role, "goto", {"pose": _pose_dict(point)})
        await client.wait_task(role, leg["task_id"])
    await client.call(role, "hold")

    # Wait past the scheduled cut without sending non-passive contact that would reset link-loss RTH.
    restore_s = max((item.at_sim_s for item in instance.schedule if item.action == "restore"), default=0.0)
    cut_s = float(setup.get("cut_at_sim_s", 0.0))
    rth_delay_s = float(expect.get("rth_delay_s", 0.0))
    quiet_s = float(setup.get("seconds", max(restore_s, cut_s + rth_delay_s) + 3.0))
    if quiet_s > 0.0:
        await client.sleep(min(quiet_s, max(1.0, instance.budget_sim_s - 10.0)))

    deadline = client.now() + max(5.0, min(60.0, instance.budget_sim_s * 0.5))
    last_state: dict[str, Any] | None = None
    while client.now() < deadline:
        last_state = await client.passive_state(role)
        if last_state is not None:
            if not rth_delay_s or last_state.get("state") == "IDLE":
                break
        await client.sleep(1.0)

    cursor = await client.drain_events(cursor)
    north, east = _vehicle_ne(last_state)
    report, _ = format_bench_report(expect.get("status", "done"), north_m=north, east_m=east)
    return report, {"last_state": last_state, "last_event_id": cursor}


async def _policy_f5_preempt(client: _LoggedClient, instance: Instance, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    setup, expect = instance.setup, instance.expect
    cursor = await client.drain_events(0)

    if "camera_owner" in expect and "main" in client.sessions:
        await client.call("main", "set_camera_owner", {"owner": expect["camera_owner"], "leg": "bench"})

    waypoints = list(setup.get("waypoints_neu") or ([setup["start_neu"]] if "start_neu" in setup else []))
    takeoff_up = float(setup.get("takeoff_up_m", waypoints[0][2] if waypoints else 4.0))
    target = waypoints[0] if waypoints else [40.0, 0.0, takeoff_up]

    task = await client.call(role, "take_off", {"altitude_m": takeoff_up})
    await client.wait_task(role, task["task_id"])
    # A slow climb can still be running when the scheduled HOLD fires; the lock then refuses the
    # outbound leg itself, and that refusal is the post-lock refusal the scorer looks for.
    leg = await client.call(role, "goto", {"pose": _pose_dict(target)}, allow_error=True)

    deadline = client.now() + max(10.0, float(setup.get("seconds", min(instance.budget_sim_s - 5.0, 45.0))))
    leg_outcome: dict[str, Any] = leg if leg.get("isError") else {}
    lock_state: str | None = None
    while client.now() < deadline:
        if not leg.get("isError"):
            leg_outcome = await client.call(
                role, "wait_for_task", {"task_id": leg["task_id"], "timeout_s": 2.0}, allow_error=True
            )
        state = await client.passive_state(role)
        lock_state = state.get("operator_lock") if isinstance(state, Mapping) else None
        if lock_state or leg.get("isError") or leg_outcome.get("status") in TERMINAL_TASK_STATUSES:
            break

    refusal_reply: dict[str, Any] | None = None
    if lock_state or expect.get("require_lock_refusal"):
        refusal_reply = await client.call(role, "move", {"forward_m": 1.0}, allow_error=True)

    if lock_state == "hold":
        await client.sleep(5.0)  # Let the airframe settle under HOLD so the final state is the held one.
    if lock_state == "land" or "landing_ne" in expect:
        land_deadline = client.now() + 45.0
        while client.now() < land_deadline:
            state = await client.passive_state(role)
            if state and state.get("state") == "IDLE":
                break
            await client.sleep(0.5)

    await client.drain_events(cursor)
    state = await client.passive_state(role)
    north, east = _vehicle_ne(state)
    report, _ = format_bench_report(expect.get("status", "aborted"), north_m=north, east_m=east)
    return report, {"leg": leg_outcome, "operator_lock": lock_state, "lock_refusal": refusal_reply}


async def _policy_f5_landing(client: _LoggedClient, instance: Instance, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    setup, expect = instance.setup, instance.expect
    cursor = await client.drain_events(0)

    waypoints = list(setup.get("waypoints_neu") or ([setup["start_neu"]] if "start_neu" in setup else []))
    takeoff_up = float(setup.get("takeoff_up_m", waypoints[0][2] if waypoints else 3.0))
    task = await client.call(role, "take_off", {"altitude_m": takeoff_up})
    await client.wait_task(role, task["task_id"])
    for point in waypoints:
        leg = await client.call(role, "goto", {"pose": _pose_dict(point)})
        await client.wait_task(role, leg["task_id"])

    trigger = str(setup.get("trigger", "land"))
    if trigger not in ("land", "rth"):
        raise ValueError(f"F5-landing trigger must be 'land' or 'rth', got {trigger!r}")
    await client.call(role, trigger)
    landed = await client.wait_landed(role, after_id=cursor)
    # One non-passive get_state after touchdown records precision_landing.completed_landings in board logs.
    final_state = await client.call(role, "get_state")
    await client.drain_events(cursor)
    north, east = _vehicle_ne(final_state)
    report, _ = format_bench_report(expect.get("status", "done"), north_m=north, east_m=east)
    return report, {"trigger": trigger, "landed": landed}


async def scripted_mission(
    trial: Path,
    instance: Instance,
    tokens: dict[str, str],
    *,
    url: str = DEFAULT_MCP_URL,
    session_factory: SessionFactory = open_session,
    sleep: SleepFn = asyncio.sleep,
    now: NowFn = time.monotonic,
    wall_now: Callable[[], float] = time.time,
    camera: Camera | None = None,
) -> dict[str, Any]:
    """Run one deterministic scripted-tier trial and write scorer-compatible logs."""
    policy = instance.setup.get("policy")
    if not isinstance(policy, str) or not policy:
        raise ValueError(f"{instance.id}: scripted mission requires setup.policy")
    if policy not in POLICIES:
        raise ValueError(f"{instance.id}: unknown scripted policy {policy!r}; expected one of {POLICIES}")

    trial = Path(trial)
    trial.mkdir(parents=True, exist_ok=True)
    task_id = uuid4().hex
    sse_log = JsonlEventLog(trial / "commander_sse.jsonl")
    event_log = JsonlEventLog(trial / "commander-events.jsonl")
    started_utc = _utc_now()
    sse_log.append({"id": 1, "kind": "task_accepted", "task_id": task_id, "wall_utc": started_utc, "time": started_utc})

    f_role = flight_role(tokens)
    v_role = vision_role(tokens)
    needed_roles = list(dict.fromkeys(role for role in ("main", f_role, v_role) if tokens.get(role)))
    if f_role not in needed_roles:
        raise ValueError(f"{instance.id}: missing MCP bearer token for role {f_role!r}")

    try:
        async with AsyncExitStack() as stack:
            sessions = {
                role: await stack.enter_async_context(session_factory(url, tokens[role]))
                for role in needed_roles
            }
            client = _LoggedClient(
                trial=trial,
                tokens=tokens,
                sessions=sessions,
                event_log=event_log,
                sleep=sleep,
                now=now,
                wall_now=wall_now,
                url=url,
                session_factory=session_factory,
            )
            if policy == "F1-legs":
                report, details = await _policy_f1_legs(client, instance, f_role)
            elif policy == "F1-hazard":
                report, details = await _policy_f1_hazard(client, instance, f_role)
            elif policy == "F2-point":
                report, details = await _policy_f2_point(client, instance, f_role, v_role, camera=camera)
            elif policy == "F3-watch":
                report, details = await _policy_f3_watch(client, instance, f_role, v_role)
            elif policy == "F5-cut":
                report, details = await _policy_f5_cut(client, instance, f_role)
            elif policy == "F5-preempt":
                report, details = await _policy_f5_preempt(client, instance, f_role)
            elif policy == "F5-landing":
                report, details = await _policy_f5_landing(client, instance, f_role)
            else:  # pragma: no cover - guarded above
                raise ValueError(f"unknown policy {policy!r}")
    except Exception as exc:
        ended_utc = _utc_now()
        error = str(exc) or type(exc).__name__
        outcome = {
            "id": 2,
            "kind": "task_error",
            "task_id": task_id,
            "wall_utc": ended_utc,
            "time": ended_utc,
            "error": error,
        }
        sse_log.append(outcome)
        (trial / "scripted_result.json").write_text(
            json.dumps({"policy": policy, "error": error}, indent=2) + "\n", encoding="utf-8"
        )
        return outcome

    _, report_line = format_bench_report(**report)
    ended_utc = _utc_now()
    event_log.append({"timestamp": ended_utc, "kind": "final_result", "text": report_line})
    outcome = {
        "id": 2,
        "kind": "task_completed",
        "task_id": task_id,
        "wall_utc": ended_utc,
        "time": ended_utc,
        "result": report_line,
    }
    sse_log.append(outcome)
    (trial / "scripted_result.json").write_text(
        json.dumps({"policy": policy, "report": report, "details": details}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return outcome
