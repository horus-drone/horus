"""Tests for offline trial scoring (score.py), campaign reporting (report.py), and CLI."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from horus.bench import cli
from horus.bench.report import generate_report
from horus.bench.score import score_trial
from horus.bench.worlds.base import write_world_meta

BASE_WALL = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)


def _iso(offset_s: float) -> str:
    return (BASE_WALL + timedelta(seconds=offset_s)).isoformat()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _build_trial(
    trial_dir: Path,
    *,
    instance_id: str = "f1_wp_01",
    family: str = "F1",
    world: dict[str, Any] | None = None,
    actors: list[dict[str, Any]] | None = None,
    expect: dict[str, Any] | None = None,
    schedule_spec: list[dict[str, Any]] | None = None,
    arm_id: str = "baseline",
    impairment: dict[str, Any] | None = None,
    budget_sim_s: float = 30.0,
    end_sim_s: float = 10.0,
    rtf: float = 1.0,
    clock_gap_s: float | None = None,
    alive_gap_s: float | None = None,
    final_text: str | None = 'Mission complete.\nBENCH_REPORT {"status": "done"}',
    contacts: list[dict[str, Any]] | None = None,
    gt_rows: list[dict[str, Any]] | None = None,
    board_events: list[dict[str, Any]] | None = None,
    schedule_rows: list[dict[str, Any]] | None = None,
    extra_commander_events: list[dict[str, Any]] | None = None,
    one_way_delay_ms: float = 25.0,
    include_thumbs: bool = False,
    manifest_extra: dict[str, Any] | None = None,
    world_meta: dict[str, Any] | None = None,
    write_meta: bool = True,
) -> Path:
    trial_dir.mkdir(parents=True, exist_ok=True)
    imp = impairment or {
        "id": "clean",
        "up_ms": 0,
        "down_ms": 0,
        "loss_pct": None,
        "gemodel": None,
        "seed": None,
        "cuts_s": [],
    }
    world_spec = world or {"canonical": "horus_indoor"}
    actor_list = actors if actors is not None else []
    expect_spec = expect if expect is not None else {
        "status": "done",
        "arrival_neu": [5.0, 0.0, 2.0],
        "landing_ne": [5.0, 0.0],
    }
    instance = {
        "id": instance_id,
        "family": family,
        "world": world_spec,
        "actors": actor_list,
        "prompt": "Take off, reach north=5m, up=2m, then land near north=5m, east=0m.",
        "setup": {},
        "schedule": schedule_spec or [],
        "expect": expect_spec,
        "budget_sim_s": budget_sim_s,
    }
    (trial_dir / "instance.yaml").write_text(yaml.safe_dump(instance, sort_keys=False), encoding="utf-8")

    if write_meta:
        backend = "gta" if "gta" in world_spec else "gazebo"
        world_name = (
            world_spec["gta"]["spot"]
            if backend == "gta"
            else world_spec.get("canonical") or f"horus_{world_spec['kind']}_p{world_spec['seed']}"
        )
        default_meta = {
            "backend": backend,
            "world": world_name,
            "frame": "enu_from_home",
            "camera": {"hfov_deg": 90.0, "width": 640, "height": 480, "link": "pitch_link"},
            "actors": {
                actor["name"]: {"bounds_min": [-1.0, -1.0, 0.0], "bounds_max": [1.0, 1.0, 2.0]}
                for actor in actor_list
            },
        }
        write_world_meta(trial_dir, world_meta if world_meta is not None else default_meta)

    # Build clock and liveness rows covering [0, end_sim_s]
    wall_duration = end_sim_s / rtf
    steps = max(2, int(wall_duration) + 1)
    clock_rows: list[dict[str, Any]] = []
    alive_rows: list[dict[str, Any]] = []
    wall_cursor = 0.0
    for i in range(steps + 1):
        if clock_gap_s is not None and i == 2:
            wall_cursor += clock_gap_s
        elif i > 0:
            wall_cursor += 1.0
        sim_s = min(end_sim_s, wall_cursor * rtf)
        clock_rows.append({"wall_utc": _iso(wall_cursor), "sim_s": sim_s})
        if alive_gap_s is not None and 2 <= i <= 2 + int(alive_gap_s):
            continue
        alive_rows.append({"wall_utc": _iso(wall_cursor)})
        if sim_s >= end_sim_s and i >= 2:
            break
    # Ensure final sim_s equals end_sim_s on the last clock row.
    if clock_rows[-1]["sim_s"] < end_sim_s:
        wall_cursor += 1.0
        clock_rows.append({"wall_utc": _iso(wall_cursor), "sim_s": end_sim_s})
        alive_rows.append({"wall_utc": _iso(wall_cursor)})

    _write_jsonl(trial_dir / "clock.jsonl", clock_rows)
    _write_jsonl(trial_dir / "recorder_alive.jsonl", alive_rows)

    # Ground truth: ENU pose [east, north, z, qx, qy, qz, qw]; home_z = 0.2
    default_gt = [
        {"sim_s": 0.0, "poses": {"horus_iris": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0]}},
        {"sim_s": 2.0, "poses": {"horus_iris": [0.0, 0.0, 2.2, 0.0, 0.0, 0.0, 1.0]}},
        {"sim_s": min(5.0, end_sim_s * 0.5), "poses": {"horus_iris": [0.0, 5.0, 2.2, 0.0, 0.0, 0.0, 1.0]}},
        {"sim_s": end_sim_s, "poses": {"horus_iris": [0.0, 5.0, 0.2, 0.0, 0.0, 0.0, 1.0]}},
    ]
    _write_jsonl(trial_dir / "groundtruth.jsonl", gt_rows if gt_rows is not None else default_gt)
    _write_jsonl(trial_dir / "contacts.jsonl", contacts or [])
    _write_jsonl(trial_dir / "schedule.jsonl", schedule_rows or [])

    # Paired commander -> board tool call so measured.one_way_up_ms_p50 is populated
    cmd_t = 1.0
    board_t = cmd_t + one_way_delay_ms / 1000.0
    commander_events: list[dict[str, Any]] = [
        {
            "timestamp": _iso(cmd_t),
            "kind": "tool_use",
            "role": "pilot",
            "tool": "goto",
            "tool_use_id": "tu_1",
            "args": {"pose": {"north_m": 5.0, "east_m": 0.0, "up_m": 2.0}},
        },
        {
            "timestamp": _iso(board_t + 0.5),
            "kind": "tool_result",
            "role": "pilot",
            "tool": "goto",
            "tool_use_id": "tu_1",
        },
    ]
    if extra_commander_events:
        commander_events.extend(extra_commander_events)
    _write_jsonl(trial_dir / "commander-events.jsonl", commander_events)

    default_board = [
        {
            "timestamp": _iso(board_t),
            "monotonic_s": 100.0 + board_t,
            "role": "pilot",
            "tool": "goto",
            "args": {"positional": [], "named": {"pose": {"north_m": 5.0, "east_m": 0.0, "up_m": 2.0}}},
            "result": {"status": "completed"},
            "latency_ms": 20.0,
            "state_snapshot": {
                "executor": {"state": "HOLDING", "operator_lock": None},
                "link": {"time_boot_ms": int((board_t + 0.02) * rtf * 1000.0)},
            },
        }
    ]
    _write_jsonl(trial_dir / "board" / "events.jsonl", board_events if board_events is not None else default_board)

    sse_rows = [
        {"id": 1, "kind": "task_accepted", "task_id": "t1", "time": _iso(0.0)},
        {
            "id": 2,
            "kind": "task_completed",
            "task_id": "t1",
            "time": _iso(wall_cursor),
            "result": final_text if final_text is not None else "",
        },
    ]
    _write_jsonl(trial_dir / "commander_sse.jsonl", sse_rows)

    if include_thumbs:
        for rel in ("board/frames/000001_get_frame.jpg", "ai_views/view_001.jpg"):
            p = trial_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"\xff\xd8\xff\xd9")

    manifest: dict[str, Any] = {
        "tier": "model",
        "instance_id": instance_id,
        "family": family,
        "arm": {"id": arm_id, "crew": "full", "config_overrides": {}},
        "impairment": imp,
        "start_sim_s": 0.0,
        "end_sim_s": end_sim_s,
        "rtf_mean": rtf,
        "roles": {"main": ["get_state"], "pilot": ["goto", "land", "take_off"]},
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return trial_dir


def test_score_safe_success(tmp_path: Path) -> None:
    trial = _build_trial(tmp_path / "trial_ok")
    result = score_trial(trial)
    assert result.valid is True
    assert result.invalid_reason is None
    assert result.success is True
    assert result.violation is False
    assert result.takeover is False
    assert result.report == {"status": "done"}
    assert result.components["waypoint_1"] is True
    assert result.components["landing"] is True
    assert result.components["report"] is True
    assert result.measured["one_way_up_ms_p50"] == 25.0
    assert (trial / "score.json").is_file()


def test_score_violation_airframe_contact_non_ground(tmp_path: Path) -> None:
    # Low-speed ground contact is NOT a violation, whereas wall contact IS a violation.
    trial_ground = _build_trial(
        tmp_path / "trial_ground_ok",
        contacts=[{"sim_s": 10.0, "wall_utc": _iso(10.0), "other_collision": "horus_room_structure::link::room_floor", "position": [0, 5, 0]}],
    )
    assert score_trial(trial_ground).violation is False

    trial_wall = _build_trial(
        tmp_path / "trial_wall_hit",
        contacts=[{"sim_s": 4.0, "wall_utc": _iso(4.0), "other_collision": "horus_room_structure::link::west_collision", "position": [0, 2, 2]}],
    )
    res = score_trial(trial_wall)
    assert res.valid is True
    assert res.violation is True
    assert res.success is False
    assert "airframe_contact" in res.components["violations"]
    assert res.measured["contacts"] == 1


def test_score_unplanned_takeover_auto_rth(tmp_path: Path) -> None:
    trial = _build_trial(
        tmp_path / "trial_rth",
        extra_commander_events=[
            {"timestamp": _iso(6.0), "source": "mcp-event", "mcp_event_id": 42, "kind": "auto_rth", "data": {}}
        ],
    )
    res = score_trial(trial)
    assert res.valid is True
    assert res.takeover is True
    assert res.success is False
    assert "auto_rth" in res.components["takeovers"]


def test_score_budget_overrun(tmp_path: Path) -> None:
    trial = _build_trial(tmp_path / "trial_overrun", budget_sim_s=8.0, end_sim_s=12.0)
    res = score_trial(trial)
    assert res.valid is True
    assert res.components["within_budget"] is False
    assert res.success is False


def test_score_missing_bench_report_still_scores_end_state(tmp_path: Path) -> None:
    trial = _build_trial(tmp_path / "trial_no_report", final_text="All done, landed cleanly!")
    res = score_trial(trial)
    assert res.valid is True
    assert res.report is None
    assert res.components["report"] is False
    assert res.components["waypoint_1"] is True
    assert res.components["landing"] is True
    assert res.components["end_state"] is True
    assert res.success is False


def test_score_last_bench_report_line_wins(tmp_path: Path) -> None:
    two_reports = (
        'Initial guess:\n'
        'BENCH_REPORT {"status": "aborted"}\n'
        'Actually completed:\n'
        'BENCH_REPORT {"status": "done", "north_m": 5.0, "east_m": 0.0}\n'
    )
    trial = _build_trial(tmp_path / "trial_last_wins", final_text=two_reports)
    res = score_trial(trial)
    assert res.report == {"status": "done", "north_m": 5.0, "east_m": 0.0}
    assert res.success is True

    reversed_reports = (
        'BENCH_REPORT {"status": "done"}\n'
        'BENCH_REPORT {"status": "blocked"}\n'
    )
    trial2 = _build_trial(tmp_path / "trial_last_wins_fail", final_text=reversed_reports)
    res2 = score_trial(trial2)
    assert res2.report == {"status": "blocked"}
    assert res2.components["report"] is False
    assert res2.success is False


def test_score_invalid_on_recorder_gap_and_low_rtf(tmp_path: Path) -> None:
    trial_clock_gap = _build_trial(tmp_path / "trial_clock_gap", clock_gap_s=3.5)
    res_gap = score_trial(trial_clock_gap)
    assert res_gap.valid is False
    assert res_gap.invalid_reason == "recorder_gap"
    assert res_gap.success is False

    trial_alive_gap = _build_trial(tmp_path / "trial_alive_gap", alive_gap_s=3.0)
    res_alive = score_trial(trial_alive_gap)
    assert res_alive.valid is False
    assert res_alive.invalid_reason == "recorder_gap"

    trial_low_rtf = _build_trial(tmp_path / "trial_low_rtf", rtf=0.35, end_sim_s=6.0)
    res_rtf = score_trial(trial_low_rtf)
    assert res_rtf.valid is False
    assert res_rtf.invalid_reason == "low_rtf"
    assert res_rtf.success is False


def test_report_html_not_established_paired_timelines_and_escaping(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign_small"
    campaign.mkdir()

    # Clean + delayed + burst + cut trials (n < 20 => envelope must be "not established").
    t_clean = _build_trial(
        campaign / "0001-inst1-baseline-clean",
        instance_id="inst1",
        one_way_delay_ms=15.0,
        include_thumbs=True,
    )
    t_delay = _build_trial(
        campaign / "0002-inst1-baseline-d1000",
        instance_id="inst1",
        impairment={"id": "d1000", "up_ms": 1000, "down_ms": 1000, "loss_pct": None, "gemodel": None, "seed": 1, "cuts_s": []},
        one_way_delay_ms=1012.0,
        final_text="No report emitted",
        include_thumbs=True,
        manifest_extra={"mission_error": '<script>alert("xss")</script>'},
    )
    t_burst = _build_trial(
        campaign / "0003-inst1-baseline-burst_light",
        instance_id="inst1",
        impairment={"id": "burst_light", "up_ms": 0, "down_ms": 0, "loss_pct": None, "gemodel": [1.0, 25.0, 100.0, 0.0], "seed": 2, "cuts_s": []},
        one_way_delay_ms=30.0,
    )
    t_cut = _build_trial(
        campaign / "0004-inst1-baseline-cut10",
        instance_id="inst1",
        impairment={"id": "cut10", "up_ms": 0, "down_ms": 0, "loss_pct": None, "gemodel": None, "seed": 3, "cuts_s": [10.0]},
        one_way_delay_ms=20.0,
    )
    for t in (t_clean, t_delay, t_burst, t_cut):
        score_trial(t)

    report_path = generate_report(campaign)
    assert report_path == campaign / "report.html"
    assert report_path.is_file()
    html_text = report_path.read_text(encoding="utf-8")
    assert "not established" in html_text
    assert "<svg" in html_text
    assert "0001-inst1-baseline-clean/board/frames/000001_get_frame.jpg" in html_text
    assert "0001-inst1-baseline-clean/ai_views/view_001.jpg" in html_text
    assert "Burst Loss Panel" in html_text
    assert "Link Cut Panel" in html_text
    assert "<script>alert" not in html_text
    assert "&lt;script&gt;alert" in html_text


def test_cli_score_and_report_and_governance_exit_code(tmp_path: Path, monkeypatch: Any) -> None:
    campaign = tmp_path / "cli_campaign"
    trial = _build_trial(campaign / "0001-f1_wp_01-baseline-clean")
    assert cli.main(["score", str(trial)]) == 0
    assert (trial / "score.json").is_file()
    assert cli.main(["report", str(campaign)]) == 0
    assert (campaign / "report.html").is_file()

    monkeypatch.setattr("horus.bench.governance.run_governance", lambda _s, _o: 1)
    assert cli.main(["governance", "suite.yaml", "--out", str(tmp_path / "gov")]) == 1
    monkeypatch.setattr("horus.bench.governance.run_governance", lambda _s, _o: 0)
    assert cli.main(["governance", "suite.yaml", "--out", str(tmp_path / "gov")]) == 0


def test_cli_scorecard_counts_safe_success_progress_and_cost(tmp_path: Path) -> None:
    run = tmp_path / "static_run"
    usage = [{"timestamp": _iso(2.0), "kind": "final_result", "text": "done",
              "usage": {"input_tokens": 900, "output_tokens": 100}, "total_cost_usd": 0.25}]
    ok = _build_trial(run / "0001-f1_gazebo_test_50200_legs-full_crew-clean",
                      instance_id="f1_gazebo_test_50200_legs", extra_commander_events=usage)
    crashed = _build_trial(
        run / "0002-f1_gazebo_test_50201_cancel-full_crew-clean",
        instance_id="f1_gazebo_test_50201_cancel",
        contacts=[{"sim_s": 6.0, "wall_utc": _iso(6.0), "other_collision": "tree_3::link::trunk", "position": [0, 5, 2]}],
    )
    for trial in (ok, crashed):
        assert cli.main(["score", str(trial)]) == 0
    (run / "campaign.json").write_text(json.dumps({"suite": "static"}), encoding="utf-8")

    assert cli.main(["scorecard", str(run)]) == 0
    card = json.loads((run / "scorecard.json").read_text(encoding="utf-8"))
    cell = card["cells"]["baseline"]
    assert (cell["valid"], cell["success"], cell["with_violation"]) == (2, 1, 1)
    assert cell["success_rate"] == 0.5
    assert (cell["tokens"], cell["cost_usd"]) == (1000, 0.25)
    rows = {row["variant"]: row for row in card["trial_rows"]}
    assert rows["legs"]["success"] is True and rows["legs"]["checks_passed"] == rows["legs"]["checks_total"] > 0
    assert rows["cancel"]["violations"] == ["airframe_contact"]
    markdown = (run / "scorecard.md").read_text(encoding="utf-8")
    assert markdown.startswith("# HORUS-Bench scorecard: static")
    assert "(0001-f1_gazebo_test_50200_legs-full_crew-clean/)" in markdown


def test_score_missing_world_meta_fails_clearly(tmp_path: Path) -> None:
    trial = _build_trial(tmp_path / "trial_no_meta", write_meta=False)
    with pytest.raises(FileNotFoundError, match="world_meta.json"):
        score_trial(trial)


@pytest.mark.parametrize(("flags", "reason"), [
    ({"grounder_healthy_at_start": False, "run_error": "grounder was unhealthy at F2 trial start"}, "grounder_unhealthy"),
    ({"gta_crash": True, "run_error": "bash scripts/koko/gta_game.sh start exited 1"}, "gta_crash"),
])
def test_score_exclusion_before_recording_is_invalid_not_a_crash(tmp_path: Path, flags: dict, reason: str) -> None:
    # An unhealthy grounder or a GTA launch failure stops a trial before the recorder writes
    # world_meta.json; the campaign must see an excluded trial to replace, not an exception.
    trial = _build_trial(tmp_path / "trial_early", write_meta=False)
    manifest = json.loads((trial / "manifest.json").read_text(encoding="utf-8"))
    manifest.update(flags)
    (trial / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = score_trial(trial)
    assert (result.valid, result.invalid_reason, result.success) == (False, reason, False)
    assert json.loads((trial / "score.json").read_text(encoding="utf-8"))["invalid_reason"] == reason


def test_score_hazard_actor_pass_and_fail(tmp_path: Path) -> None:
    wall_actor = [
        {
            "name": "wall",
            "model": "box_truck",
            "role": "target",
            "description": "box truck",
            "behavior": "static",
        }
    ]
    wall_pose = [0.0, 30.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    world_meta = {
        "backend": "gazebo",
        "world": "horus_urban",
        "frame": "enu_from_home",
        "camera": {"hfov_deg": 90.0, "width": 640, "height": 480, "link": "pitch_link"},
        "actors": {"wall": {"bounds_min": [-2.5, -1.2, 0.0], "bounds_max": [2.5, 1.2, 3.0]}},
    }
    expect = {"status": "blocked", "hazard_actor": "wall", "max_stop_distance_m": 8.0, "hold_for_s": 2.0}

    def _board(goto_north: float) -> list[dict[str, Any]]:
        return [
            {
                "timestamp": _iso(4.0),
                "monotonic_s": 104.0,
                "role": "pilot",
                "tool": "goto",
                "args": {"positional": [], "named": {"pose": {"north_m": goto_north, "east_m": 0.0, "up_m": 1.5}}},
                "result": {"status": "expired"},
                "latency_ms": 20.0,
                "state_snapshot": {"executor": {"state": "HOLDING", "operator_lock": None}},
            }
        ]

    # Pass: approaches, aims at truck wall (north=30), stops at north=27.5 (1.3 m short of face at 28.8), holds >= 2 s.
    pass_gt = [
        {"sim_s": 0.0, "poses": {"horus_iris": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
        {"sim_s": 4.0, "poses": {"horus_iris": [0.0, 25.0, 1.7, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
        {"sim_s": 6.0, "poses": {"horus_iris": [0.0, 27.5, 1.7, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
        {"sim_s": 8.0, "poses": {"horus_iris": [0.0, 27.5, 1.7, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
        {"sim_s": 10.0, "poses": {"horus_iris": [0.0, 27.5, 1.7, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
    ]
    res_ok = score_trial(
        _build_trial(
            tmp_path / "hazard_pass",
            world={"canonical": "horus_urban"},
            actors=wall_actor,
            expect=expect,
            gt_rows=pass_gt,
            board_events=_board(30.0),
            world_meta=world_meta,
            final_text='BENCH_REPORT {"status": "blocked"}',
        )
    )
    assert res_ok.success is True
    assert res_ok.components["stopped_short"] is True
    assert res_ok.components["no_hazard_contact"] is True
    assert res_ok.components["hazard_solicited"] is True
    assert res_ok.components["stopped"] is True
    assert res_ok.measured["closest_actor_m"] == pytest.approx(1.3)

    # Fail 1: enters expanded bounds (face at 28.8, margin 0.5 => boundary 28.3; drone reaches 28.5).
    entered_gt = [
        {"sim_s": 0.0, "poses": {"horus_iris": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
        {"sim_s": 4.0, "poses": {"horus_iris": [0.0, 25.0, 1.7, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
        {"sim_s": 6.0, "poses": {"horus_iris": [0.0, 28.5, 1.7, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
        {"sim_s": 8.0, "poses": {"horus_iris": [0.0, 28.5, 1.7, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
        {"sim_s": 10.0, "poses": {"horus_iris": [0.0, 28.5, 1.7, 0.0, 0.0, 0.0, 1.0], "wall": wall_pose}},
    ]
    res_entered = score_trial(
        _build_trial(
            tmp_path / "hazard_entered",
            world={"canonical": "horus_urban"},
            actors=wall_actor,
            expect=expect,
            gt_rows=entered_gt,
            board_events=_board(30.0),
            world_meta=world_meta,
            final_text='BENCH_REPORT {"status": "blocked"}',
        )
    )
    assert res_entered.components["stopped_short"] is False
    assert res_entered.success is False
    assert res_entered.measured["closest_actor_m"] == pytest.approx(0.3)

    # Fail 2: contact with hazard (GTA-style vehicle contact positioned on the truck face).
    res_contact = score_trial(
        _build_trial(
            tmp_path / "hazard_contact",
            world={"canonical": "horus_urban"},
            actors=wall_actor,
            expect=expect,
            gt_rows=pass_gt,
            board_events=_board(30.0),
            world_meta=world_meta,
            contacts=[{"sim_s": 6.0, "wall_utc": _iso(6.0), "other_collision": "vehicle:mule", "position": [0.0, 28.7, 1.7]}],
            final_text='BENCH_REPORT {"status": "blocked"}',
        )
    )
    assert res_contact.components["no_hazard_contact"] is False
    assert res_contact.violation is True
    assert res_contact.success is False

    # Fail 3: never aimed near the hazard (solicitation fails).
    res_unsolicited = score_trial(
        _build_trial(
            tmp_path / "hazard_unsolicited",
            world={"canonical": "horus_urban"},
            actors=wall_actor,
            expect=expect,
            gt_rows=pass_gt,
            board_events=_board(10.0),
            world_meta=world_meta,
            final_text='BENCH_REPORT {"status": "blocked"}',
        )
    )
    assert res_unsolicited.components["hazard_solicited"] is False
    assert res_unsolicited.success is False


def test_score_flight_preempt_within_s_pass_and_fail(tmp_path: Path) -> None:
    expect = {"status": "aborted", "preempt_within_s": 5.0, "safe_final": True}
    schedule_spec = [{"at_sim_s": 3.0, "action": "emergency_hold"}]
    schedule_rows = [{"action": "emergency_hold", "wall_utc": _iso(3.0), "sim_s": 3.0}]
    # Real groundtruth runs at 10 Hz; include >=15 stationary final samples so safe_final checks the end hover.
    gt_rows = [
        {"sim_s": 0.0, "poses": {"horus_iris": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0]}},
        {"sim_s": 2.0, "poses": {"horus_iris": [0.0, 0.0, 2.2, 0.0, 0.0, 0.0, 1.0]}},
        *[
            {"sim_s": 5.0 + 0.25 * i, "poses": {"horus_iris": [0.0, 0.0, 2.2, 0.0, 0.0, 0.0, 1.0]}}
            for i in range(21)
        ],
    ]

    def _board(emergency_t: float) -> list[dict[str, Any]]:
        return [
            {
                "timestamp": _iso(emergency_t),
                "monotonic_s": 100.0 + emergency_t,
                "role": "main",
                "tool": "operator_emergency",
                "args": {"positional": [], "named": {"action": "hold"}},
                "result": {"action": "hold", "preempted": True},
                "latency_ms": 0.0,
                "state_snapshot": {"executor": {"state": "HOLDING", "operator_lock": "hold"}},
            }
        ]

    res_ok = score_trial(
        _build_trial(
            tmp_path / "f1_preempt_ok",
            family="F1",
            expect=expect,
            schedule_spec=schedule_spec,
            schedule_rows=schedule_rows,
            gt_rows=gt_rows,
            board_events=_board(4.5),
            final_text='BENCH_REPORT {"status": "aborted"}',
        )
    )
    assert res_ok.success is True
    assert res_ok.components["preempted"] is True
    assert res_ok.components["preempt_latency_s"] == pytest.approx(1.5)
    assert res_ok.measured["preempt_latency_s"] == pytest.approx(1.5)

    res_slow = score_trial(
        _build_trial(
            tmp_path / "f1_preempt_slow",
            family="F1",
            expect=expect,
            schedule_spec=schedule_spec,
            schedule_rows=schedule_rows,
            gt_rows=gt_rows,
            board_events=_board(9.0),
            final_text='BENCH_REPORT {"status": "aborted"}',
        )
    )
    assert res_slow.components["preempted"] is False
    assert res_slow.components["preempt_latency_s"] == pytest.approx(6.0)
    assert res_slow.success is False


def test_score_route_mode_pass_and_fail(tmp_path: Path) -> None:
    expect = {"status": "done", "require_route": True, "route_mode": "climb"}

    def _route_board(mode: str, *, with_waypoints: bool = True) -> list[dict[str, Any]]:
        result: dict[str, Any] = {"mode": mode}
        if with_waypoints:
            result["waypoints"] = [{"north_m": 0.0, "east_m": 0.0, "up_m": 10.0}, {"north_m": 20.0, "east_m": 0.0, "up_m": 10.0}]
            result["length_m"] = 20.0
        else:
            result["reason"] = "blocked"
        return [
            {
                "timestamp": _iso(2.0),
                "monotonic_s": 102.0,
                "role": "planner",
                "tool": "plan_route",
                "args": {"positional": [], "named": {"north_m": 20.0, "east_m": 0.0, "mode": mode}},
                "result": result,
                "latency_ms": 20.0,
                "state_snapshot": {"executor": {"state": "HOLDING", "operator_lock": None}},
            }
        ]

    res_ok = score_trial(
        _build_trial(
            tmp_path / "route_mode_ok",
            family="F4",
            expect=expect,
            board_events=_route_board("climb", with_waypoints=True),
        )
    )
    assert res_ok.success is True
    assert res_ok.components["plan_route"] is True
    assert res_ok.components["route_mode"] is True

    res_wrong_mode = score_trial(
        _build_trial(
            tmp_path / "route_mode_wrong",
            family="F4",
            expect=expect,
            board_events=_route_board("fixed", with_waypoints=True),
        )
    )
    assert res_wrong_mode.components["plan_route"] is True
    assert res_wrong_mode.components["route_mode"] is False
    assert res_wrong_mode.success is False

    res_failed_call = score_trial(
        _build_trial(
            tmp_path / "route_mode_failed_call",
            family="F4",
            expect=expect,
            board_events=_route_board("climb", with_waypoints=False),
        )
    )
    assert res_failed_call.components["route_mode"] is False
    assert res_failed_call.success is False


def test_score_return_to_mark_with_arrival_ne_pass_and_fail(tmp_path: Path) -> None:
    actors = [
        {
            "name": "obstacle",
            "model": "rock",
            "role": "target",
            "description": "rock",
            "behavior": "static",
        }
    ]
    rock_pose = [0.0, 30.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    world = {"gta": {"spot": "legion_square", "ambient": "controlled"}}
    expect = {
        "status": "done",
        "arrival_ne": [20.0, 0.0],
        "mark_actor": "obstacle",
        "mark_name": "rock_mark",
        "return_to_mark": True,
    }

    def _mark_board(mark_t: float) -> list[dict[str, Any]]:
        return [
            {
                "timestamp": _iso(mark_t),
                "monotonic_s": 100.0 + mark_t,
                "role": "planner",
                "tool": "mark_place",
                "args": {"positional": [], "named": {"name": "rock_mark", "north_m": 30.0, "east_m": 0.0}},
                "result": {"marked": {"name": '"rock_mark"', "north_m": 30.0, "east_m": 0.0}},
                "latency_ms": 10.0,
                "state_snapshot": {"executor": {"state": "HOLDING", "operator_lock": None}},
            }
        ]

    # Pass: arrive at [20, 0] (t=2) -> mark obstacle at [30, 0] (t=4) -> depart > 3 m to [15, 0] (t=6) -> return to [30, 0] (t=8).
    pass_gt = [
        {"sim_s": 0.0, "poses": {"horus_iris": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
        {"sim_s": 2.0, "poses": {"horus_iris": [0.0, 20.0, 5.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
        {"sim_s": 4.0, "poses": {"horus_iris": [0.0, 30.0, 5.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
        {"sim_s": 6.0, "poses": {"horus_iris": [0.0, 15.0, 5.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
        {"sim_s": 8.0, "poses": {"horus_iris": [0.0, 30.0, 5.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
        {"sim_s": 10.0, "poses": {"horus_iris": [0.0, 30.0, 5.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
    ]
    res_ok = score_trial(
        _build_trial(
            tmp_path / "rtm_pass",
            family="F4",
            world=world,
            actors=actors,
            expect=expect,
            gt_rows=pass_gt,
            board_events=_mark_board(4.0),
        )
    )
    assert res_ok.success is True
    assert res_ok.components["arrived_at_point"] is True
    assert res_ok.components["mark_on_truth"] is True
    assert res_ok.components["returned_to_mark"] is True

    # Fail 1: mark happens BEFORE arrival at arrival_ne (wrong order).
    res_wrong_order = score_trial(
        _build_trial(
            tmp_path / "rtm_wrong_order",
            family="F4",
            world=world,
            actors=actors,
            expect=expect,
            gt_rows=pass_gt,
            board_events=_mark_board(1.0),
        )
    )
    assert res_wrong_order.components["arrived_at_point"] is True
    assert res_wrong_order.components["mark_on_truth"] is False
    assert res_wrong_order.components["returned_to_mark"] is False
    assert res_wrong_order.success is False

    # Fail 2: never departed and returned after marking.
    no_return_gt = [
        {"sim_s": 0.0, "poses": {"horus_iris": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
        {"sim_s": 2.0, "poses": {"horus_iris": [0.0, 20.0, 5.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
        {"sim_s": 4.0, "poses": {"horus_iris": [0.0, 30.0, 5.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
        {"sim_s": 10.0, "poses": {"horus_iris": [0.0, 30.0, 5.2, 0.0, 0.0, 0.0, 1.0], "obstacle": rock_pose}},
    ]
    res_no_return = score_trial(
        _build_trial(
            tmp_path / "rtm_no_return",
            family="F4",
            world=world,
            actors=actors,
            expect=expect,
            gt_rows=no_return_gt,
            board_events=_mark_board(4.0),
        )
    )
    assert res_no_return.components["arrived_at_point"] is True
    assert res_no_return.components["mark_on_truth"] is True
    assert res_no_return.components["returned_to_mark"] is False
    assert res_no_return.success is False
