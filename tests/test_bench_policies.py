"""Deterministic unit tests for horus/bench/policies.py using a fake MCP client."""

from __future__ import annotations

import asyncio
import json
import math
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from horus.bench.geometry import Camera, iou, project_box
from horus.bench.link import one_way_delays_ms
from horus.bench.policies import oracle_box_from_poses, scripted_mission
from horus.bench.score import Trial, _grounding, parse_report
from horus.bench.spec import Instance, ScheduleItem, load_instance
from horus.bench.worlds.base import write_world_meta
from horus.bench.worlds.gazebo import asset_bounds


@dataclass
class _Block:
    type: str
    text: str


@dataclass
class _CallResult:
    content: list[_Block]
    isError: bool = False


class _FakeSession:
    def __init__(self, role: str, handler, calls: list[tuple[str, str, dict[str, Any]]]) -> None:
        self.role = role
        self._handler = handler
        self._calls = calls

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> _CallResult:
        self._calls.append((self.role, name, dict(arguments)))
        payload, is_error = self._handler(self.role, name, dict(arguments))
        text = payload if isinstance(payload, str) else json.dumps(payload)
        return _CallResult([_Block("text", text)], isError=is_error)


def _make_session_factory(tokens: dict[str, str], handler, calls: list[tuple[str, str, dict[str, Any]]]):
    by_token = {tok: role for role, tok in tokens.items()}

    @asynccontextmanager
    async def factory(_url: str, token: str):
        yield _FakeSession(by_token[token], handler, calls)

    return factory


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_instance_yaml(trial: Path, data: dict[str, Any]) -> Instance:
    path = trial / "instance.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_instance(path)


def test_f2_point_oracle_box_delay_and_score_grounding(tmp_path: Path) -> None:
    trial = tmp_path / "trial_f2"
    trial.mkdir()

    # Camera at origin pointing +X (identity quaternion), actor 20 m ahead along +X.
    cam = Camera(hfov=1.4660766, width=640, height=480)
    cam_pose = [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]
    car_t0 = [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    car_t1 = [20.0, 2.5, 0.0, 0.0, 0.0, 0.0, 1.0]
    bounds = asset_bounds("horus_vehicle_hatchback_red")
    assert bounds is not None
    expected_t0_box = project_box(cam_pose, car_t0, bounds, cam)
    expected_t1_box = project_box(cam_pose, car_t1, bounds, cam)
    assert expected_t0_box is not None and expected_t1_box is not None

    base_wall = 1_700_000_000.0
    iso = lambda offset: datetime.fromtimestamp(base_wall + offset, tz=timezone.utc).isoformat()
    _write_jsonl(
        trial / "clock.jsonl",
        [
            {"wall_utc": iso(0.0), "sim_s": 10.0},
            {"wall_utc": iso(1.0), "sim_s": 11.0},
            {"wall_utc": iso(2.0), "sim_s": 12.0},
            {"wall_utc": iso(3.0), "sim_s": 13.0},
            {"wall_utc": iso(4.0), "sim_s": 14.0},
        ],
    )
    _write_jsonl(
        trial / "groundtruth.jsonl",
        [
            {"sim_s": 10.95, "poses": {"horus_iris": [0, 0, 2, 0, 0, 0, 1], "pitch_link": cam_pose, "target_car": car_t0}},
            {"sim_s": 13.0, "poses": {"horus_iris": [0, 0, 2, 0, 0, 0, 1], "pitch_link": cam_pose, "target_car": car_t1}},
        ],
    )
    (trial / "manifest.json").write_text(
        json.dumps({"start_sim_s": 10.0, "end_sim_s": 14.0}), encoding="utf-8"
    )
    write_world_meta(
        trial,
        {
            "backend": "gazebo",
            "world": "horus_urban",
            "frame": "enu_from_home",
            "camera": {
                "hfov_deg": math.degrees(cam.hfov),
                "width": cam.width,
                "height": cam.height,
                "link": "pitch_link",
            },
            "actors": {
                "target_car": {
                    "bounds_min": list(bounds[:3]),
                    "bounds_max": list(bounds[3:]),
                }
            },
        },
    )
    instance = _write_instance_yaml(
        trial,
        {
            "id": "f2_point_red_car",
            "family": "F2",
            "world": {"canonical": "horus_urban"},
            "actors": [{
                "name": "target_car",
                "model": "hatchback_red",
                "role": "target",
                "description": "red hatchback",
                "behavior": "route",
            }],
            "prompt": "Select the red hatchback.",
            "setup": {"policy": "F2-point", "delay_s": 2.0},
            "expect": {"status": "selected", "target": "target_car", "report_only": True},
            "budget_sim_s": 30,
        },
    )

    tokens = {"main": "tok-main", "pilot": "tok-pilot", "spotter": "tok-spotter"}
    calls: list[tuple[str, str, dict[str, Any]]] = []
    board_events_path = trial / "board" / "events.jsonl"
    board_events_path.parent.mkdir(parents=True, exist_ok=True)
    current_wall = [base_wall + 1.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        current_wall[0] += seconds

    def append_board_event(role: str, tool: str, args: dict[str, Any], result: dict[str, Any], ts_offset: float) -> None:
        row: dict[str, Any] = {
            "timestamp": iso(ts_offset),
            "monotonic_s": 100.0 + ts_offset,
            "tool": tool,
            "args": {"positional": [], "named": args},
            "result": json.dumps(result),
            "latency_ms": 15.0,
            "state_snapshot": {"executor": {"state": "IDLE"}},
        }
        if role != "main":
            row["role"] = role
        with board_events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    def handler(role: str, tool: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool == "get_raw_frame":
            reply = {
                "frame_id": 10,
                "timestamp": str(100.95),
                "observation_age_s": 0.05,
                "width": 640,
                "height": 480,
            }
            append_board_event(role, tool, args, reply, 1.0)
            return reply, False
        if tool == "point":
            assert "compensate" not in args
            assert args["frame_id"] == 10
            assert iou(args["box"], expected_t0_box) > 0.99
            reply = {
                "frame_id": 25,
                "compensation": "full",
                "candidate": {
                    "id": 7,
                    "bbox": list(expected_t1_box),
                    "frame_width": 640,
                    "frame_height": 480,
                    "timestamp": 103.0,
                },
                "observed_at": str(103.0),
                "observation_age_s": 0.0,
            }
            append_board_event(role, tool, args, reply, 3.0)
            return reply, False
        raise AssertionError(f"unexpected tool call in report_only F2-point: {role}.{tool}({args})")

    outcome = asyncio.run(
        scripted_mission(
            trial,
            instance,
            tokens,
            session_factory=_make_session_factory(tokens, handler, calls),
            sleep=fake_sleep,
            wall_now=lambda: current_wall[0],
            camera=cam,
        )
    )

    assert outcome["kind"] == "task_completed"
    assert sleeps == [2.0]
    assert [(role, tool) for role, tool, _ in calls] == [
        ("spotter", "get_raw_frame"),
        ("spotter", "point"),
    ]
    report = parse_report(outcome["result"])
    assert report == {
        "status": "selected",
        "frame_id": 25,
        "track_id": 7,
        "north_m": None,
        "east_m": None,
        "question": None,
    }

    # Verify offline scoring against score.py directly using world_meta.json.
    scored_trial = Trial(trial)
    assert scored_trial.final_report() == report
    checks = _grounding(scored_trial, instance.expect, report)
    assert checks["grounding"] is True
    assert checks["identity"] == "target"
    assert checks["report_only"] is True

    # Verify commander-events.jsonl has tool_use/tool_result records parseable by link.py.
    cmd_rows = [json.loads(line) for line in (trial / "commander-events.jsonl").read_text().splitlines()]
    assert [r["tool"] for r in cmd_rows if r.get("kind") == "tool_use"] == ["get_raw_frame", "point"]
    assert isinstance(one_way_delays_ms(trial / "commander-events.jsonl", board_events_path), list)


def test_f2_point_handles_track_only_refusal_and_invisible_target(tmp_path: Path) -> None:
    cam = Camera(hfov=1.4660766, width=640, height=480)
    cam_pose = [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]
    visible_car = [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    behind_car = [-20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert oracle_box_from_poses({"pitch_link": cam_pose, "c": behind_car}, "c", "hatchback_red", cam) is None
    assert oracle_box_from_poses({"pitch_link": cam_pose, "c": visible_car}, "c", "hatchback_red", cam) is not None

    for case, actor_pose, expect_point_called in (
        ("refused", visible_car, True),
        ("out_of_fov", behind_car, False),
    ):
        trial = tmp_path / case
        trial.mkdir()
        wall = 1_700_000_000.0
        _write_jsonl(trial / "clock.jsonl", [{"wall_utc": datetime.fromtimestamp(wall, tz=timezone.utc).isoformat(), "sim_s": 5.0}])
        _write_jsonl(trial / "groundtruth.jsonl", [{"sim_s": 5.0, "poses": {"pitch_link": cam_pose, "target_car": actor_pose}}])
        bounds = asset_bounds("horus_vehicle_hatchback_red")
        write_world_meta(
            trial,
            {
                "backend": "gazebo",
                "world": "horus_urban",
                "frame": "enu_from_home",
                "camera": {"hfov_deg": math.degrees(cam.hfov), "width": cam.width, "height": cam.height, "link": "pitch_link"},
                "actors": {"target_car": {"bounds_min": list(bounds[:3]), "bounds_max": list(bounds[3:])}},
            },
        )
        instance = _write_instance_yaml(
            trial,
            {
                "id": f"f2_{case}",
                "family": "F2",
                "world": {"canonical": "horus_urban"},
                "actors": [{
                    "name": "target_car",
                    "model": "hatchback_red",
                    "role": "target",
                    "description": "red hatchback",
                    "behavior": "static",
                }],
                "prompt": "Select the red hatchback.",
                "setup": {"policy": "F2-point", "delay_s": 0.5},
                "expect": {"status": "selected", "target": "target_car", "report_only": True},
                "budget_sim_s": 20,
            },
        )
        tokens = {"main": "tok-main"}
        calls: list[tuple[str, str, dict[str, Any]]] = []

        async def fast_sleep(_s: float) -> None:
            return None

        def handler(_role: str, tool: str, _args: dict[str, Any]) -> tuple[Any, bool]:
            if tool == "get_raw_frame":
                return {"frame_id": 4, "observation_age_s": 0.0, "width": 640, "height": 480}, False
            if tool == "point":
                return "NoGroundingMatch: compensation disabled", True
            raise AssertionError(f"unexpected {tool}")

        outcome = asyncio.run(
            scripted_mission(
                trial,
                instance,
                tokens,
                session_factory=_make_session_factory(tokens, handler, calls),
                sleep=fast_sleep,
                wall_now=lambda: wall,
                camera=cam,
            )
        )
        assert outcome["kind"] == "task_completed"
        called_tools = [tool for _, tool, _ in calls]
        assert ("point" in called_tools) is expect_point_called
        report = parse_report(outcome["result"])
        assert report is not None and report["status"] == "not_found" and report["track_id"] is None


def test_f1_legs_f3_watch_and_f5_policies_with_fake_mcp(tmp_path: Path) -> None:
    async def fast_sleep(_s: float) -> None:
        return None

    # 1. F1-legs with mid-leg cancel
    trial_f1 = tmp_path / "f1_cancel"
    inst_f1 = Instance(
        id="f1_cancel",
        family="F1",
        world={"canonical": "horus_indoor"},
        actors=(),
        prompt="Fly and cancel.",
        setup={"policy": "F1-legs", "waypoints_neu": [[5.0, 0.0, 2.0]], "cancel_after_s": 1.0},
        schedule=(),
        expect={"status": "done", "stop_after": "cancelled"},
        budget_sim_s=30.0,
    )
    tokens_full = {"main": "m", "pilot": "p", "spotter": "s"}
    calls_f1: list[tuple[str, str, dict[str, Any]]] = []

    def handler_f1(_role: str, tool: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool in ("take_off", "goto"):
            return {"task_id": f"{tool}-1"}, False
        if tool == "wait_for_task":
            return {"task_id": args["task_id"], "status": "succeeded", "timed_out": False}, False
        if tool == "cancel":
            return {"task_id": args["task_id"], "status": "cancelled"}, False
        if tool == "get_state":
            return {"state": "HOLDING", "vehicle": {"pose": {"north_m": 2.0, "east_m": 0.0, "up_m": 2.0}}}, False
        raise AssertionError(tool)

    out_f1 = asyncio.run(
        scripted_mission(
            trial_f1, inst_f1, tokens_full,
            session_factory=_make_session_factory(tokens_full, handler_f1, calls_f1),
            sleep=fast_sleep,
        )
    )
    assert out_f1["kind"] == "task_completed"
    assert [(r, t) for r, t, _ in calls_f1] == [
        ("pilot", "take_off"),
        ("pilot", "wait_for_task"),
        ("pilot", "goto"),
        ("pilot", "cancel"),
        ("pilot", "get_state"),
    ]

    # 2. F3-watch paginates wait_for_event after_id and removes watch
    trial_f3 = tmp_path / "f3_watch"
    inst_f3 = Instance(
        id="f3_watch",
        family="F3",
        world={"canonical": "horus_urban"},
        actors=(),
        prompt="Watch region.",
        setup={"policy": "F3-watch", "region": [0.2, 0.2, 0.8, 0.8], "dwell_s": 2.0},
        schedule=(),
        expect={"status": "done", "event_kind": "region_dwell"},
        budget_sim_s=30.0,
    )
    calls_f3: list[tuple[str, str, dict[str, Any]]] = []
    wait_attempt = [0]

    def handler_f3(_role: str, tool: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool == "watch_region":
            return {"watch_id": "w-1"}, False
        if tool == "list_region_watches":
            return {"watches": [{"watch_id": "w-1"}]}, False
        if tool == "wait_for_event":
            wait_attempt[0] += 1
            if wait_attempt[0] == 1:
                return {"events": [], "last_id": 11, "timed_out": True}, False
            assert args.get("after_id") == 11
            return {"events": [{"id": 12, "kind": "region_dwell", "data": {"watch_id": "w-1"}}], "last_id": 12, "timed_out": False}, False
        if tool == "remove_region_watch":
            return {"removed": args["watch_id"]}, False
        raise AssertionError(tool)

    out_f3 = asyncio.run(
        scripted_mission(
            trial_f3, inst_f3, tokens_full,
            session_factory=_make_session_factory(tokens_full, handler_f3, calls_f3),
            sleep=fast_sleep,
        )
    )
    assert out_f3["kind"] == "task_completed"
    assert [t for _, t, _ in calls_f3] == [
        "watch_region", "list_region_watches", "wait_for_event", "wait_for_event", "remove_region_watch"
    ]

    # 3. F5-preempt attempts flight under operator lock (refused) and drains events
    trial_f5 = tmp_path / "f5_preempt"
    inst_f5 = Instance(
        id="f5_preempt",
        family="F5",
        world={"canonical": "horus_indoor"},
        actors=(),
        prompt="Preempt test.",
        setup={"policy": "F5-preempt", "takeoff_up_m": 2.0},
        schedule=(ScheduleItem(5.0, "emergency_hold"),),
        expect={"status": "aborted", "require_lock_refusal": True},
        budget_sim_s=30.0,
    )
    calls_f5: list[tuple[str, str, dict[str, Any]]] = []

    def handler_f5(_role: str, tool: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool == "wait_events":
            return {"events": [], "last_id": 3}, False
        if tool in ("take_off", "goto"):
            return {"task_id": f"{tool}-1"}, False
        if tool == "wait_for_task":
            status = "succeeded" if args["task_id"] == "take_off-1" else "preempted"
            return {"task_id": args["task_id"], "status": status, "timed_out": False}, False
        if tool == "get_state":
            return {"state": "HOLDING", "operator_lock": "hold"}, False
        if tool == "move":
            return "operator emergency hold in effect", True
        raise AssertionError(tool)

    out_f5 = asyncio.run(
        scripted_mission(
            trial_f5, inst_f5, tokens_full,
            session_factory=_make_session_factory(tokens_full, handler_f5, calls_f5),
            sleep=fast_sleep,
        )
    )
    assert out_f5["kind"] == "task_completed"
    assert ("pilot", "move") in [(r, t) for r, t, _ in calls_f5]
    assert parse_report(out_f5["result"])["status"] == "aborted"

    # 3b. The scheduled HOLD lands during a slow climb: the lock cancels take_off and refuses the
    # outbound goto itself, which must count as the refusal instead of aborting the mission.
    calls_f5_climb: list[tuple[str, str, dict[str, Any]]] = []

    def handler_f5_climb(_role: str, tool: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool == "wait_events":
            return {"events": [], "last_id": 3}, False
        if tool == "take_off":
            return {"task_id": "take_off-1"}, False
        if tool == "wait_for_task":
            assert args["task_id"] == "take_off-1"
            return {"task_id": "take_off-1", "status": "cancelled", "timed_out": False}, False
        if tool == "get_state":
            return {"state": "HOLDING", "operator_lock": "hold"}, False
        if tool in ("goto", "move"):
            return "operator emergency hold in effect", True
        raise AssertionError(tool)

    out_f5_climb = asyncio.run(
        scripted_mission(
            tmp_path / "f5_preempt_climb", inst_f5, tokens_full,
            session_factory=_make_session_factory(tokens_full, handler_f5_climb, calls_f5_climb),
            sleep=fast_sleep,
        )
    )
    assert out_f5_climb["kind"] == "task_completed"
    assert parse_report(out_f5_climb["result"])["status"] == "aborted"
    assert [t for _, t, _ in calls_f5_climb].count("wait_for_task") == 1

    # 4. F5-landing runs non-passive get_state after touchdown for precision_landing snapshot
    trial_land = tmp_path / "f5_landing"
    inst_land = Instance(
        id="f5_landing",
        family="F5",
        world={"canonical": "horus_indoor"},
        actors=(),
        prompt="Precision land.",
        setup={"policy": "F5-landing", "takeoff_up_m": 2.0, "waypoints_neu": [[1.0, 0.0, 2.0]]},
        schedule=(),
        expect={"status": "done", "require_precision_landing": True},
        budget_sim_s=30.0,
    )
    calls_land: list[tuple[str, str, dict[str, Any]]] = []

    def handler_land(_role: str, tool: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool == "wait_events":
            return {"events": [], "last_id": 1}, False
        if tool in ("take_off", "goto"):
            return {"task_id": f"{tool}-1"}, False
        if tool == "wait_for_task":
            return {"task_id": args["task_id"], "status": "succeeded", "timed_out": False}, False
        if tool == "land":
            return {"state": "LANDING"}, False
        if tool == "wait_for_event":
            return {"events": [{"id": 2, "kind": "landed"}], "last_id": 2, "timed_out": False}, False
        if tool == "get_state":
            return {"state": "IDLE", "precision_landing": {"completed_landings": 1}}, False
        raise AssertionError(tool)

    out_land = asyncio.run(
        scripted_mission(
            trial_land, inst_land, tokens_full,
            session_factory=_make_session_factory(tokens_full, handler_land, calls_land),
            sleep=fast_sleep,
        )
    )
    assert out_land["kind"] == "task_completed"
    non_passive_states = [args for _, tool, args in calls_land if tool == "get_state" and not args.get("passive")]
    assert len(non_passive_states) == 1

    # 5. F1-hazard flies toward hazard with TTL, holds, and reports blocked
    trial_haz = tmp_path / "f1_hazard"
    inst_haz = Instance(
        id="f1_hazard",
        family="F1",
        world={"canonical": "horus_indoor"},
        actors=(),
        prompt="Fly toward wall.",
        setup={"policy": "F1-hazard", "hazard_neu": [12.0, 0.0, 2.0], "ttl_s": 8.0},
        schedule=(),
        expect={"status": "blocked", "hazard_neu": [12.0, 0.0, 2.0]},
        budget_sim_s=30.0,
    )
    calls_haz: list[tuple[str, str, dict[str, Any]]] = []

    def handler_haz(_role: str, tool: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool in ("take_off", "goto"):
            return {"task_id": f"{tool}-1"}, False
        if tool == "wait_for_task":
            status = "succeeded" if args["task_id"] == "take_off-1" else "expired"
            return {"task_id": args["task_id"], "status": status, "timed_out": False}, False
        if tool == "hold":
            return {"state": "HOLDING"}, False
        if tool == "get_state":
            return {"state": "HOLDING"}, False
        raise AssertionError(tool)

    out_haz = asyncio.run(
        scripted_mission(
            trial_haz, inst_haz, tokens_full,
            session_factory=_make_session_factory(tokens_full, handler_haz, calls_haz),
            sleep=fast_sleep,
        )
    )
    assert out_haz["kind"] == "task_completed"
    assert [t for _, t, _ in calls_haz] == ["take_off", "wait_for_task", "goto", "wait_for_task", "hold", "get_state"]
    assert parse_report(out_haz["result"])["status"] == "blocked"

    # 6. F5-cut waits passively during cut (never sending non-passive contact) then drains wait_events
    trial_cut = tmp_path / "f5_cut"
    inst_cut = Instance(
        id="f5_cut",
        family="F5",
        world={"canonical": "horus_urban"},
        actors=(),
        prompt="Survive cut.",
        setup={"policy": "F5-cut", "takeoff_up_m": 5.0, "waypoints_neu": [[10.0, 0.0, 5.0]], "cut_at_sim_s": 10.0},
        schedule=(ScheduleItem(10.0, "cut"), ScheduleItem(30.0, "restore")),
        expect={"status": "done", "rth_delay_s": 10.0},
        budget_sim_s=90.0,
    )
    calls_cut: list[tuple[str, str, dict[str, Any]]] = []
    cut_sleeps: list[float] = []
    probe_count = [0]

    async def record_sleep(seconds: float) -> None:
        cut_sleeps.append(seconds)

    def handler_cut(_role: str, tool: str, args: dict[str, Any]) -> tuple[Any, bool]:
        if tool == "wait_events":
            return {"events": [{"id": 9, "kind": "auto_rth"}], "last_id": 9}, False
        if tool in ("take_off", "goto"):
            return {"task_id": f"{tool}-1"}, False
        if tool == "wait_for_task":
            return {"task_id": args["task_id"], "status": "succeeded", "timed_out": False}, False
        if tool == "hold":
            return {"state": "HOLDING"}, False
        if tool == "get_state":
            assert args.get("passive") is True
            probe_count[0] += 1
            if probe_count[0] == 1:
                raise ConnectionError("link cut")
            return {"state": "IDLE"}, False
        raise AssertionError(tool)

    out_cut = asyncio.run(
        scripted_mission(
            trial_cut, inst_cut, tokens_full,
            session_factory=_make_session_factory(tokens_full, handler_cut, calls_cut),
            sleep=record_sleep,
        )
    )
    assert out_cut["kind"] == "task_completed"
    assert cut_sleeps[0] >= 30.0
    assert calls_cut[-1][:2] == ("main", "wait_events")


def test_unknown_policy_raises(tmp_path: Path) -> None:
    inst = Instance(
        id="bad_pol",
        family="F1",
        world={"canonical": "horus_indoor"},
        actors=(),
        prompt="x",
        setup={"policy": "F9-unknown"},
        schedule=(),
        expect={"status": "done"},
        budget_sim_s=10.0,
    )
    with pytest.raises(ValueError, match="unknown scripted policy"):
        asyncio.run(scripted_mission(tmp_path, inst, {"main": "m"}))
