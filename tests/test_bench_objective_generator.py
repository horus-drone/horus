"""Tests for the prompt-driven GTA V objective generator (issue #54)."""

from __future__ import annotations

import json
import struct
from array import array
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from horus.bench.cli import main as bench_cli_main
from horus.bench.geometry import camera_from_meta, project_box
from horus.bench.objective_generator import (
    DEFAULT_RUNS,
    ActorSpec,
    EnvironmentSpec,
    HeuristicMissionAgent,
    LlmMissionAgent,
    LookAlikeSpec,
    MissionSpec,
    ObjectiveSpec,
    PlacementHint,
    PlaceSpec,
    SuccessRule,
    TerrainOracle,
    TimingSpec,
    check_mission,
    drone_prompt_for,
    generate_mission,
    load_mission,
    parse_objective_report,
    realize_mission,
    render_objective_paper_html,
    render_objective_paper_md,
    replay_saved_mission,
    resolve_seeds,
    run_mission_batch,
    save_mission,
    score_objective_run,
    write_summary,
)
from horus.bench.worlds.base import write_world_meta
from horus.bench.worlds.gta import GtaWorld
import horus.bench.worlds.gta as gta_mod
from horus.maps.heights import HEADER, MAGIC, NO_HIT, SURVEY_FORMAT, TILE_VERSION, build_height_directory


def _build_synthetic_heightmap(
    tmp_path: Path,
    *,
    origin: tuple[float, float, float] = (195.0, -933.0, 0.0),
    water_east_min: float | None = None,
    wall_north_band: tuple[float, float] | None = None,
) -> Path:
    """Create a 2x2 tile (500 m x 500 m) HSRV height directory centered on origin."""
    survey = tmp_path / "survey"
    survey.mkdir(parents=True, exist_ok=True)
    n = 50
    cell_m = 5.0
    home_z = 30.0
    rest = 0.121
    meta = {
        "format": SURVEY_FORMAT,
        "version": 1,
        "tile_m": 250.0,
        "cell_m": cell_m,
        "cells_per_side": n,
        "origin": {"x": origin[0], "y": origin[1], "heading_deg": origin[2]},
        "home_ground_z": home_z,
        "rest_above_ground_m": rest,
        "box": [-250.0, -250.0, 249.0, 249.0],
    }
    (survey / "survey.json").write_text(json.dumps(meta), encoding="utf-8")

    for tx in (-1, 0):
        for ty in (-1, 0):
            cells = array("h", [int(round(home_z * 10))] * (n * n))
            for j in range(n):
                north_m = (ty * n + j + 0.5) * cell_m
                for i in range(n):
                    east_m = (tx * n + i + 0.5) * cell_m
                    idx = j * n + i
                    if water_east_min is not None and east_m >= water_east_min:
                        cells[idx] = NO_HIT
                    elif wall_north_band is not None and wall_north_band[0] <= north_m <= wall_north_band[1]:
                        cells[idx] = int(round((home_z + 25.0) * 10))
            hits = sum(1 for h in cells if h != NO_HIT)
            header = HEADER.pack(MAGIC, TILE_VERSION, n, tx, ty, cell_m, hits)
            (survey / f"{tx}_{ty}.bin").write_bytes(header + cells.tobytes())

    out = tmp_path / "heights"
    build_height_directory(survey, out, origin=origin)
    return out


def _sample_mission(
    *,
    mission_id: str = "gas_station_night",
    prompt: str = "a red car parked at a gas station, at night, in the rain",
    difficulty: str = "medium",
    timed: bool = True,
    budget_sim_s: float | None = 180.0,
    objectives: tuple[ObjectiveSpec, ...] | None = None,
    look_alikes: tuple[LookAlikeSpec, ...] | None = None,
    weather: str | None = "RAIN",
    hour: int | None = 22,
    ambient: str = "controlled",
    place: PlaceSpec | None = None,
    task: str | None = None,
) -> MissionSpec:
    if place is None:
        place = PlaceSpec(
            name="Davis Gas Station",
            description="Gas station forecourt in south Los Santos",
            x=-70.0,
            y=-1763.0,
            heading_deg=0.0,
            z=None,
            radius_m=90.0,
        )
    if objectives is None:
        objectives = (
            ObjectiveSpec(
                id="red_car",
                description="red hatchback car",
                actor=ActorSpec.from_catalog("hatchback_red"),
                motion="static",
                distance_m=(20.0, 60.0),
                success=SuccessRule(proof="either", timing="sighting", accuracy_m=5.0),
            ),
        )
    if look_alikes is None:
        look_alikes = (
            LookAlikeSpec(
                id="blue_car_decoy",
                description="blue hatchback car",
                actor=ActorSpec.from_catalog("hatchback_blue"),
                motion="static",
                near_objective=objectives[0].id,
                near_distance_m=(8.0, 20.0),
                distance_m=(20.0, 60.0),
            ),
        )
    return MissionSpec(
        id=mission_id,
        prompt=prompt,
        task=task or "Search around Davis Gas Station and find the parked red hatchback car. Say done when finished.",
        difficulty=difficulty,
        place=place,
        environment=EnvironmentSpec(weather=weather, hour=hour, freeze_time=True, ambient=ambient),
        timing=TimingSpec(timed=timed, budget_sim_s=budget_sim_s),
        objectives=objectives,
        look_alikes=look_alikes,
        difficulty_factors=("nighttime", "rain", "1 look-alike nearby"),
    )


def _write_synthetic_run(
    run_dir: Path,
    mission: MissionSpec,
    *,
    seed: int,
    poses_by_t: list[tuple[float, dict[str, list[float]]]],
    report: dict[str, Any] | None,
    board_events: list[dict[str, Any]] | None = None,
    start_sim_s: float = 0.0,
    end_sim_s: float | None = None,
    manifest_extra: dict[str, Any] | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    save_mission(mission, run_dir / "mission.yaml")
    (run_dir / "seed.json").write_text(json.dumps({"seed": seed, "mission_id": mission.id}), encoding="utf-8")

    base_wall = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    iso = lambda s: (base_wall + timedelta(seconds=s)).isoformat()

    times = [t for t, _ in poses_by_t]
    actual_end = end_sim_s if end_sim_s is not None else (times[-1] if times else start_sim_s)
    clock_rows = [{"wall_utc": iso(t), "sim_s": t} for t in sorted(set([start_sim_s, *times, actual_end]))]
    (run_dir / "clock.jsonl").write_text("\n".join(json.dumps(r) for r in clock_rows) + "\n", encoding="utf-8")
    (run_dir / "groundtruth.jsonl").write_text(
        "\n".join(json.dumps({"sim_s": t, "poses": poses}) for t, poses in poses_by_t) + "\n",
        encoding="utf-8",
    )

    actor_names = [obj.id for obj in mission.objectives] + [la.id for la in mission.look_alikes]
    write_world_meta(
        run_dir,
        {
            "backend": "gta",
            "world": mission.place.spot or mission.id,
            "frame": "enu_from_home",
            "camera": {"hfov_deg": 84.0, "width": 640, "height": 480, "link": "pitch_link"},
            "actors": {
                name: {"bounds_min": [-2.0, -1.0, 0.0], "bounds_max": [2.0, 1.0, 1.6]}
                for name in actor_names
            },
        },
    )

    (run_dir / "board").mkdir(exist_ok=True)
    (run_dir / "board" / "events.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (board_events or [])) + ("\n" if board_events else ""),
        encoding="utf-8",
    )

    sse_rows = [{"id": 1, "kind": "task_accepted", "task_id": "t1", "time": iso(start_sim_s)}]
    if report is not None:
        sse_rows.append({
            "id": 2,
            "kind": "task_completed",
            "task_id": "t1",
            "time": iso(actual_end),
            "result": f"Found targets.\nOBJECTIVE_REPORT {json.dumps(report)}",
        })
    (run_dir / "commander_sse.jsonl").write_text("\n".join(json.dumps(r) for r in sse_rows) + "\n", encoding="utf-8")
    (run_dir / "commander-events.jsonl").write_text("", encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps({
            "mission_id": mission.id,
            "difficulty": mission.difficulty,
            "seed": seed,
            "start_sim_s": start_sim_s,
            "end_sim_s": actual_end,
            **(manifest_extra or {}),
        }),
        encoding="utf-8",
    )
    return run_dir


# --- Schema, serialization, and seed realization ---


def test_mission_schema_roundtrip_and_arbitrary_gta_location(tmp_path: Path) -> None:
    mission = _sample_mission()
    path = save_mission(mission, tmp_path / "mission.yaml")
    reloaded = load_mission(path)
    assert reloaded == mission
    assert reloaded.place.spot is None
    assert (reloaded.place.x, reloaded.place.y) == (-70.0, -1763.0)
    assert reloaded.environment.weather == "RAIN"
    assert reloaded.environment.hour == 22


def test_schema_rejects_invalid_weather_prop_motion_and_actor_limit() -> None:
    raw = _sample_mission().to_dict()
    bad_weather = {**raw, "environment": {**raw["environment"], "weather": "TORNADO"}}
    with pytest.raises(ValueError, match="weather"):
        MissionSpec.from_dict(bad_weather)

    bad_prop = {
        **raw,
        "objectives": [{
            "id": "moving_bench",
            "description": "bench",
            "actor": "bench",
            "motion": "route",
        }],
        "look_alikes": [],
    }
    with pytest.raises(ValueError, match="prop"):
        MissionSpec.from_dict(bad_prop)

    bad_untimed = {**raw, "timing": {"timed": False, "budget_sim_s": 120.0}}
    with pytest.raises(ValueError, match="null"):
        MissionSpec.from_dict(bad_untimed)

    too_many = {
        **raw,
        "objectives": [
            {"id": f"obj_{i}", "description": f"car {i}", "actor": "sedan", "motion": "static"}
            for i in range(33)
        ],
        "look_alikes": [],
    }
    with pytest.raises(ValueError, match="32"):
        MissionSpec.from_dict(too_many)


def test_same_seed_same_mission_and_different_seeds_shuffle_details() -> None:
    mission = _sample_mission(
        objectives=(
            ObjectiveSpec(
                id="moving_person",
                description="person in orange",
                actor=ActorSpec.from_catalog("person_orange"),
                motion="route",
                distance_m=(20.0, 60.0),
                success=SuccessRule(proof="camera", timing="track", duration_s=30.0, accuracy_m=4.0),
            ),
        ),
    )
    a1 = realize_mission(mission, seed=1001)
    a2 = realize_mission(mission, seed=1001)
    b = realize_mission(mission, seed=1002)

    assert a1.to_gta_request("t1") == a2.to_gta_request("t1")
    assert (a1.objectives[0].north_m, a1.objectives[0].east_m) != (b.objectives[0].north_m, b.objectives[0].east_m)
    assert len(a1.objectives[0].route) >= 3
    req = a1.to_gta_request("trial-1")
    assert req["scene"] == {"weather": "RAIN", "hour": 22, "freeze_time": True}


# --- Terrain oracle, automatic checker, and agent revision loop ---


def test_terrain_checker_rejects_water_and_walls_on_synthetic_heightmap(tmp_path: Path) -> None:
    heights_dir = _build_synthetic_heightmap(
        tmp_path,
        origin=(195.0, -933.0, 0.0),
        water_east_min=15.0,
        wall_north_band=(18.0, 32.0),
    )
    oracle = TerrainOracle.from_dir(heights_dir)
    assert oracle.source == "heightmap"
    assert oracle.classify_local(0.0, 0.0, 195.0, -933.0).status == "solid"
    assert oracle.classify_local(0.0, 30.0, 195.0, -933.0).status == "water"
    assert oracle.classify_local(20.0, -10.0, 195.0, -933.0).status == "wall"

    # Mission with a fixed placement hint right inside the water zone must be rejected.
    water_mission = _sample_mission(
        prompt="a red car at Legion Square",
        weather="CLEAR",
        hour=12,
        place=PlaceSpec("Legion Square", "plaza", 195.0, -933.0, 0.0, None, 90.0, spot="legion_square"),
        objectives=(
            ObjectiveSpec(
                id="red_car",
                description="red hatchback car",
                actor=ActorSpec.from_catalog("hatchback_red"),
                motion="static",
                placement_hint=PlacementHint(north_m=0.0, east_m=40.0, jitter_m=0.0),
                success=SuccessRule(proof="either", timing="sighting", accuracy_m=5.0),
            ),
        ),
        look_alikes=(),
    )
    report = check_mission(water_mission, terrain=oracle, check_seeds=(1,))
    assert not report.approved
    assert any(issue.code in ("placement_failed", "actor_on_water") for issue in report.errors)


def test_checker_catches_prompt_mismatches_and_anti_cheat_leaks() -> None:
    bad = _sample_mission(
        prompt="find a red car and track a walking person for 30 seconds at night in the rain",
        difficulty="easy",
        weather="CLEAR",
        hour=13,
        task="Fly to north 30 m, east 15 m and ignore look-alike blue_car_decoy.",
    )
    report = check_mission(bad)
    codes = {issue.code for issue in report.errors}
    assert not report.approved
    assert "prompt_time_mismatch" in codes
    assert "prompt_weather_mismatch" in codes
    assert "prompt_motion_mismatch" in codes
    assert "prompt_tracking_mismatch" in codes
    assert "task_leaks_coordinates" in codes
    assert "task_leaks_spoiler" in codes
    assert "task_leaks_actor_id" in codes


def test_agent_checker_revision_loop_fixes_issues_on_second_round() -> None:
    bad_dict = _sample_mission(weather="CLEAR", hour=12, task="Go to north 25 m east 10 m.").to_dict()
    good_dict = _sample_mission(weather="RAIN", hour=22).to_dict()
    calls: list[list[dict[str, str]]] = []

    def fake_complete(messages: list[dict[str, str]]) -> str:
        calls.append(list(messages))
        return json.dumps(bad_dict if len(calls) == 1 else good_dict)

    agent = LlmMissionAgent(complete_fn=fake_complete)
    res = generate_mission("a red car parked at a gas station, at night, in the rain", agent=agent, max_rounds=3)
    assert res.report.approved
    assert res.rounds == 2
    assert len(calls) == 2
    # Second call includes the checker's "fix this" feedback.
    assert "prompt_time_mismatch" in calls[1][-1]["content"]
    assert "task_leaks_coordinates" in calls[1][-1]["content"]


@pytest.mark.parametrize(
    ("prompt", "expect_diff", "expect_weather", "expect_night", "expect_timed"),
    [
        ("a red car parked at a gas station, at night, in the rain", "medium", "RAIN", True, True),
        ("a hard search in the city", "hard", None, None, True),
        ("find a dog and track a walking person for 30 seconds, untimed, in foggy dusk", "hard", "FOGGY", False, False),
    ],
)
def test_heuristic_agent_generates_checker_approved_missions(
    prompt: str,
    expect_diff: str,
    expect_weather: str | None,
    expect_night: bool | None,
    expect_timed: bool,
) -> None:
    res = generate_mission(prompt, agent=HeuristicMissionAgent(), max_rounds=4, check_seeds=(1, 2))
    assert res.report.approved, res.report.to_feedback_prompt()
    assert res.mission.difficulty == expect_diff
    if expect_weather is not None:
        assert res.mission.environment.weather == expect_weather
    if expect_night is True:
        assert res.mission.environment.hour in {20, 21, 22, 23, 0, 1, 2, 3, 4}
    assert res.mission.timing.timed is expect_timed


# --- Objective paper & anti-cheat separation ---


def test_objective_paper_contains_all_six_sections_and_drone_never_sees_it() -> None:
    mission = _sample_mission()
    seeded = realize_mission(mission, seed=42)
    md = render_objective_paper_md(seeded)
    html_doc = render_objective_paper_html(seeded)

    for text in (md, html_doc):
        assert mission.prompt in text
        assert mission.place.name in text
        assert "red_car" in text
        assert "blue_car_decoy" in text
        assert "42" in text
        assert mission.difficulty in text
        assert "Never show this sheet to the drone" in text or "never show this sheet to the drone" in text
    assert "<svg" in html_doc
    assert "Legend: H = Home" in md

    # Drone prompt never leaks coordinates, look-alike IDs, or the objective paper.
    dp = drone_prompt_for(mission)
    assert "blue_car_decoy" not in dp
    assert "Objective Paper" not in dp
    assert "OBJECTIVE_REPORT" in dp


# --- Multi-objective scorer (any order, wrong picks free, camera/map, track duration, timed/untimed) ---


def test_scorer_any_order_partial_score_and_zero_penalty_for_lookalikes(tmp_path: Path) -> None:
    objectives = (
        ObjectiveSpec("obj_a", "red hatchback", ActorSpec.from_catalog("hatchback_red"), "static",
                      success=SuccessRule(proof="map_spot", timing="sighting", accuracy_m=3.0)),
        ObjectiveSpec("obj_b", "delivery truck", ActorSpec.from_catalog("delivery_truck"), "static",
                      success=SuccessRule(proof="map_spot", timing="sighting", accuracy_m=6.0)),
        ObjectiveSpec("obj_c", "person in blue", ActorSpec.from_catalog("person_blue"), "static",
                      success=SuccessRule(proof="map_spot", timing="sighting", accuracy_m=2.0)),
    )
    look_alikes = (
        LookAlikeSpec("decoy_1", "blue hatchback", ActorSpec.from_catalog("hatchback_blue"), "static",
                      near_objective="obj_a"),
    )
    mission = _sample_mission(
        mission_id="three_objs",
        prompt="find three targets",
        weather="CLEAR",
        hour=12,
        objectives=objectives,
        look_alikes=look_alikes,
    )
    # ENU poses: [east, north, up, qx, qy, qz, qw]
    poses = {
        "horus_iris": [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0],
        "pitch_link": [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0],
        "obj_a": [10.0, 20.0, 0.0, 0.0, 0.0, 0.0, 1.0],   # N=20, E=10
        "obj_b": [-15.0, 30.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # N=30, E=-15
        "obj_c": [25.0, -10.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # N=-10, E=25
        "decoy_1": [16.0, 22.0, 0.0, 0.0, 0.0, 0.0, 1.0], # N=22, E=16
    }
    # Drone submits obj_b first, obj_a second (any order, no objective_id), marks decoy_1 (wrong pick),
    # and misses obj_c by 3.5 m (obj_c requires accuracy_m=2.0).
    report = {
        "status": "done",
        "answers": [
            {"north_m": 32.0, "east_m": -14.0, "sim_s": 25.0},   # matches obj_b (err ~2.2 m <= 6 m)
            {"north_m": 22.0, "east_m": 16.0, "sim_s": 30.0},    # decoy_1 -> wrong pick, costs nothing
            {"north_m": 21.0, "east_m": 11.0, "sim_s": 35.0},    # matches obj_a (err ~1.4 m <= 3 m)
            {"north_m": -13.5, "east_m": 25.0, "sim_s": 40.0},   # near obj_c but 3.5 m > 2.0 m -> miss
        ],
    }
    run_dir = _write_synthetic_run(
        tmp_path / "run_3obj",
        mission,
        seed=101,
        poses_by_t=[(float(t), poses) for t in range(0, 51, 5)],
        report=report,
    )
    res = score_objective_run(run_dir)
    assert res.valid is True
    assert res.drone_said_done is True
    assert res.objectives_found == 2
    assert res.objectives_total == 3
    assert res.score == pytest.approx(2 / 3, abs=1e-4)
    assert res.wrong_picks == 2  # decoy + too-inaccurate obj_c pick, zero penalty


def test_scorer_camera_proof_distinguishes_objective_from_lookalike(tmp_path: Path) -> None:
    mission = _sample_mission(
        mission_id="cam_proof",
        prompt="find red car",
        weather="CLEAR",
        hour=12,
        objectives=(
            ObjectiveSpec("red_car", "red hatchback", ActorSpec.from_catalog("hatchback_red"), "static",
                          success=SuccessRule(proof="camera", timing="sighting", accuracy_m=5.0, min_iou=0.3)),
        ),
        look_alikes=(
            LookAlikeSpec("blue_car", "blue hatchback", ActorSpec.from_catalog("hatchback_blue"), "static",
                          near_objective="red_car"),
        ),
    )
    cam = camera_from_meta({"camera": {"hfov_deg": 84.0, "width": 640, "height": 480, "link": "pitch_link"}})
    cam_pose = [0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1.0]
    red_pose = [22.0, -3.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    blue_pose = [22.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    bounds = (-2.0, -1.0, 0.0, 2.0, 1.0, 1.6)
    red_box = project_box(cam_pose, red_pose, bounds, cam)
    blue_box = project_box(cam_pose, blue_pose, bounds, cam)
    assert red_box is not None and blue_box is not None

    base_wall = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    board = [{
        "timestamp": (base_wall + timedelta(seconds=10.0)).isoformat(),
        "monotonic_s": 110.0,
        "tool": "get_frame",
        "result": {
            "frame_id": 7,
            "timestamp": 110.0,
            "width": 640,
            "height": 480,
            "candidate_table": [
                {"id": 1, "bbox": list(red_box)},
                {"id": 2, "bbox": list(blue_box)},
            ],
        },
    }]
    poses = {"horus_iris": [0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1.0], "pitch_link": cam_pose, "red_car": red_pose, "blue_car": blue_pose}

    # Marking the look-alike (track_id=2) scores 0.
    bad_dir = _write_synthetic_run(
        tmp_path / "cam_wrong", mission, seed=1,
        poses_by_t=[(float(t), poses) for t in range(0, 21, 5)],
        board_events=board,
        report={"status": "done", "answers": [{"frame_id": 7, "track_id": 2}]},
    )
    bad_score = score_objective_run(bad_dir)
    assert bad_score.objectives_found == 0
    assert bad_score.score == 0.0
    assert bad_score.wrong_picks == 1

    # Marking the true objective (track_id=1) scores 1.0.
    good_dir = _write_synthetic_run(
        tmp_path / "cam_right", mission, seed=1,
        poses_by_t=[(float(t), poses) for t in range(0, 21, 5)],
        board_events=board,
        report={"status": "done", "answers": [{"frame_id": 7, "track_id": 1}]},
    )
    good_score = score_objective_run(good_dir)
    assert good_score.objectives_found == 1
    assert good_score.score == 1.0
    assert good_score.per_objective[0].proof_used == "camera"


def test_scorer_moving_objective_requires_30s_tracking_not_single_sighting(tmp_path: Path) -> None:
    mission = _sample_mission(
        mission_id="track_30s",
        prompt="track a walking person for 30 seconds",
        weather="CLEAR",
        hour=12,
        objectives=(
            ObjectiveSpec(
                "walker",
                "walking person",
                ActorSpec.from_catalog("person_orange"),
                "route",
                success=SuccessRule(proof="map_spot", timing="track", duration_s=30.0, accuracy_m=3.0, max_gap_s=5.0),
            ),
        ),
        look_alikes=(),
    )
    # Person walks east at 1 m/s from t=0..45s: east = 10 + t, north = 20.
    poses_by_t = [
        (float(t), {
            "horus_iris": [10.0 + t, 10.0, 8.0, 0.0, 0.0, 0.0, 1.0],
            "pitch_link": [10.0 + t, 10.0, 8.0, 0.0, 0.0, 0.0, 1.0],
            "walker": [10.0 + float(t), 20.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        })
        for t in range(0, 46, 2)
    ]

    # Single sighting is NOT enough.
    one_dir = _write_synthetic_run(
        tmp_path / "track_one", mission, seed=5, poses_by_t=poses_by_t,
        report={"status": "done", "answers": [{"north_m": 20.0, "east_m": 20.0, "sim_s": 10.0}]},
    )
    assert score_objective_run(one_dir).objectives_found == 0

    # 12 s track is too short.
    short_samples = [{"north_m": 20.0, "east_m": 10.0 + t, "sim_s": float(t)} for t in range(4, 17, 4)]
    short_dir = _write_synthetic_run(
        tmp_path / "track_short", mission, seed=5, poses_by_t=poses_by_t,
        report={"status": "done", "answers": [{"track_samples": short_samples}]},
    )
    short_score = score_objective_run(short_dir)
    assert short_score.objectives_found == 0
    assert "below_30s" in short_score.per_objective[0].reason

    # Continuous 32 s track (every 4 s from t=4..36) passes!
    full_samples = [{"north_m": 20.0, "east_m": 10.0 + t, "sim_s": float(t)} for t in range(4, 37, 4)]
    full_dir = _write_synthetic_run(
        tmp_path / "track_full", mission, seed=5, poses_by_t=poses_by_t,
        report={"status": "done", "answers": [{"track_samples": full_samples}]},
    )
    full_score = score_objective_run(full_dir)
    assert full_score.objectives_found == 1
    assert full_score.score == 1.0
    assert full_score.per_objective[0].track_duration_s == pytest.approx(32.0)


def test_scorer_timed_cutoff_vs_untimed_mission(tmp_path: Path) -> None:
    objs = (
        ObjectiveSpec("obj_1", "red car", ActorSpec.from_catalog("hatchback_red"), "static",
                      success=SuccessRule(proof="map_spot", timing="sighting", accuracy_m=5.0)),
        ObjectiveSpec("obj_2", "blue car", ActorSpec.from_catalog("hatchback_blue"), "static",
                      success=SuccessRule(proof="map_spot", timing="sighting", accuracy_m=5.0)),
    )
    poses = {
        "horus_iris": [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0],
        "pitch_link": [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0],
        "obj_1": [10.0, 20.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "obj_2": [-10.0, 25.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    }
    report = {
        "status": "done",
        "answers": [
            {"north_m": 20.0, "east_m": 10.0, "sim_s": 40.0},
            {"north_m": 25.0, "east_m": -10.0, "sim_s": 85.0},
        ],
    }
    poses_by_t = [(float(t), poses) for t in range(0, 95, 5)]

    timed_mission = _sample_mission(
        mission_id="timed_60s", prompt="find two cars", weather="CLEAR", hour=12,
        timed=True, budget_sim_s=60.0, objectives=objs, look_alikes=(),
    )
    timed_dir = _write_synthetic_run(tmp_path / "timed", timed_mission, seed=7, poses_by_t=poses_by_t, report=report)
    timed_score = score_objective_run(timed_dir)
    assert timed_score.timed is True
    assert timed_score.timed_out is True
    assert timed_score.objectives_found == 1
    assert timed_score.score == pytest.approx(0.5)

    untimed_mission = _sample_mission(
        mission_id="untimed_run", prompt="find two cars, untimed", weather="CLEAR", hour=12,
        timed=False, budget_sim_s=None, objectives=objs, look_alikes=(),
    )
    untimed_dir = _write_synthetic_run(tmp_path / "untimed", untimed_mission, seed=7, poses_by_t=poses_by_t, report=report)
    untimed_score = score_objective_run(untimed_dir)
    assert untimed_score.timed is False
    assert untimed_score.timed_out is False
    assert untimed_score.objectives_found == 2
    assert untimed_score.score == pytest.approx(1.0)


# --- 20-seed runner, replay, difficulty summary, CLI, and GtaWorld integration ---


def test_20_seed_runner_replay_and_difficulty_summary(tmp_path: Path) -> None:
    assert DEFAULT_RUNS == 20
    with pytest.raises(ValueError, match="distinct"):
        resolve_seeds(seeds=[1, 2, 2])

    easy_m = _sample_mission(mission_id="easy_m", difficulty="easy", weather="CLEAR", hour=12, look_alikes=())
    hard_m = _sample_mission(mission_id="hard_m", difficulty="hard", weather="RAIN", hour=22)

    def fake_executor(run_dir: Path, seeded: Any, prompt_text: str) -> None:
        # Verify the drone prompt never leaks the objective paper.
        assert "Objective Paper" not in prompt_text
        obj = seeded.objectives[0]
        hit = (seeded.seed % 2 == 0) if seeded.mission.difficulty == "hard" else True
        poses = {
            "horus_iris": [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0],
            "pitch_link": [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0],
            obj.id: [obj.east_m, obj.north_m, 0.0, 0.0, 0.0, 0.0, 1.0],
        }
        for la in seeded.look_alikes:
            poses[la.id] = [la.east_m, la.north_m, 0.0, 0.0, 0.0, 0.0, 1.0]
        ans = {"north_m": obj.north_m if hit else obj.north_m + 50.0, "east_m": obj.east_m, "sim_s": 20.0}
        _write_synthetic_run(
            run_dir,
            seeded.mission,
            seed=seeded.seed,
            poses_by_t=[(0.0, poses), (20.0, poses), (25.0, poses)],
            report={"status": "done", "answers": [ans]},
        )

    easy_out = run_mission_batch(easy_m, tmp_path / "easy_batch", executor=fake_executor)
    hard_out = run_mission_batch(hard_m, tmp_path / "hard_batch", executor=fake_executor)

    assert len(easy_out.seeds) == 20
    assert len(set(easy_out.seeds)) == 20
    assert len(easy_out.scores) == 20
    # Every run saved prompt, mission, seed, objective paper, GTA request, and result.
    sample_run = easy_out.run_dirs[0]
    for fname in ("prompt.txt", "mission.yaml", "seed.json", "seeded_mission.yaml",
                  "objective_paper.md", "objective_paper.html", "gta_request.json", "result.json"):
        assert (sample_run / fname).is_file()

    # Replay reuses saved mission + saved 20 seeds with identical GTA actor placements.
    replay_out = replay_saved_mission(tmp_path / "hard_batch", tmp_path / "hard_replay", executor=fake_executor)
    assert replay_out.seeds == hard_out.seeds
    orig_req = json.loads((hard_out.run_dirs[0] / "gta_request.json").read_text(encoding="utf-8"))
    repl_req = json.loads((replay_out.run_dirs[0] / "gta_request.json").read_text(encoding="utf-8"))
    assert orig_req == repl_req

    # Report aggregated by difficulty.
    sum_json, sum_md, summary = write_summary([tmp_path / "easy_batch", tmp_path / "hard_batch"], tmp_path / "combined")
    assert sum_json.is_file() and sum_md.is_file()
    assert summary["by_difficulty"]["easy"]["mean_score"] == pytest.approx(1.0)
    assert summary["by_difficulty"]["hard"]["mean_score"] == pytest.approx(0.5)
    assert "| easy |" in sum_md.read_text(encoding="utf-8")
    assert "| hard |" in sum_md.read_text(encoding="utf-8")


def test_gta_world_accepts_arbitrary_origin_scene_and_seeded_actors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    trial_dir = tmp_path / "trial_obj"
    trial_dir.mkdir()

    monkeypatch.setattr(gta_mod, "_game_running", lambda: True)
    monkeypatch.setattr(GtaWorld, "_wait_progress", lambda self, states: None)

    mission = _sample_mission()
    seeded = realize_mission(mission, seed=77)
    world_cfg = {
        "origin": {"x": mission.place.x, "y": mission.place.y, "heading_deg": 0.0, "z": None, "radius_m": 90.0},
        "name": mission.id,
        "ambient": "controlled",
        "scene": {"weather": "RAIN", "hour": 22, "freeze_time": True},
    }
    instance = SimpleNamespace(
        id="obj_inst",
        actors=(),
        setup={"seeded_actors": [a.to_gta_actor() for a in seeded.all_actors]},
    )
    world = GtaWorld(world_cfg, scripts_dir=scripts_dir)
    world.spawn(instance, trial_dir, placement=77)  # type: ignore[arg-type]

    req = json.loads(world.request.read_text(encoding="utf-8"))
    assert req["origin"] == {"x": -70.0, "y": -1763.0, "heading_deg": 0.0, "z": None}
    assert req["scene"] == {"weather": "RAIN", "hour": 22, "freeze_time": True}
    assert [a["name"] for a in req["actors"]] == [a.id for a in seeded.all_actors]


def test_cli_objective_subcommands_end_to_end(tmp_path: Path) -> None:
    gen_dir = tmp_path / "gen"
    assert bench_cli_main([
        "objective", "generate", "a red car parked at a gas station, at night, in the rain",
        "--out", str(gen_dir), "--provider", "heuristic", "--seed", "11",
    ]) == 0
    assert (gen_dir / "mission.yaml").is_file()
    assert (gen_dir / "objective_paper.html").is_file()

    assert bench_cli_main(["objective", "check", str(gen_dir / "mission.yaml"), "--seeds", "11,12"]) == 0
    assert bench_cli_main([
        "objective", "paper", str(gen_dir / "mission.yaml"), "--seed", "99", "--out", str(tmp_path / "paper99"),
    ]) == 0
    assert (tmp_path / "paper99" / "objective_paper.md").is_file()

    run_dir = tmp_path / "batch"
    assert bench_cli_main([
        "objective", "run", str(gen_dir / "mission.yaml"), "--out", str(run_dir), "--runs", "3", "--mode", "dry-run",
    ]) == 0
    assert len(list((run_dir / "runs").iterdir())) == 3

    replay_dir = tmp_path / "replay"
    assert bench_cli_main([
        "objective", "replay", str(run_dir), "--out", str(replay_dir), "--mode", "dry-run",
    ]) == 0
    assert json.loads((run_dir / "seeds.json").read_text()) == json.loads((replay_dir / "seeds.json").read_text())


def test_parse_objective_report_parses_last_valid_line() -> None:
    text = (
        "Searching complete.\n"
        'OBJECTIVE_REPORT {"status": "done", "answers": [{"north_m": 12.5, "east_m": -4.0}]}\n'
    )
    parsed = parse_objective_report(text)
    assert parsed == {"status": "done", "answers": [{"north_m": 12.5, "east_m": -4.0}]}
