"""Deterministic unit tests for sim/scripts/bench_world.py (pure placement, scenario, SDF)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from horus.bench.spec import Actor
from sim.scripts.bench_world import (
    BENCH_GROUP,
    MAX_HOME_DIST_M,
    MIN_HOME_DIST_M,
    MIN_SEPARATION_M,
    _parser,
    build_scenario,
    entity_factory_request,
    entity_remove_request,
    place_actors,
    spawn_world,
)
from sim.scripts.civilian_life import MotionEngine
from sim.scripts.civilian_spec import load_scenario, point_in_polygon
from sim.worldgen.surface import TriangulatedGrid

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_layout() -> dict:
    return {
        "world": "horus_urban_p1001",
        "kind": "urban",
        "seed": 1001,
        "home": [0, 0],
        "bounds": {"x": [-100, 100], "y": [-100, 100]},
        "ground": None,
        "areas": {
            # Home plaza is too close (<25 m), so placement must skip it for the outer park/clearing.
            "plazas": [{"center": [0, 0], "half_size": 9.0}],
            "parks": [{"center": [38, 0], "half_size": 12.0}],
            "roads": {"x": [-40.0, 40.0], "y": [-40.0, 40.0]},
        },
    }


def _sample_actors() -> tuple[Actor, ...]:
    return (
        Actor("target_car", "horus_vehicle_hatchback_red", "target", "red hatchback", "static"),
        Actor("moving_car", "horus_vehicle_sedan", "distractor", "moving sedan", "route"),
        Actor("target_dog", "horus_animal_dog", "target", "wandering dog", "wander"),
        Actor("walker_1", "person_red_kinematic", "ambient", "walking person", "route"),
        Actor("sitter_1", "horus_person_sitting_a", "ambient", "sitting person", "idle"),
        Actor("prop_rock", "horus_rock_a", "ambient", "boulder", "static"),
    )


def _assert_placement_invariants(placed, areas, home=(0.0, 0.0)) -> None:
    for actor in placed:
        d_home = math.dist((actor.x, actor.y), home)
        assert MIN_HOME_DIST_M <= d_home <= MAX_HOME_DIST_M, (actor.name, d_home)
        assert point_in_polygon((actor.x, actor.y), areas[actor.area_index].polygon)
    for i, a in enumerate(placed):
        for b in placed[i + 1 :]:
            assert math.dist((a.x, a.y), (b.x, b.y)) >= MIN_SEPARATION_M - 1e-9


@pytest.mark.parametrize(
    "layout_path",
    [
        ROOT / "sim/worlds/horus_forest.layout.json",
        ROOT / "sim/worlds/horus_urban.layout.json",
    ],
)
def test_place_actors_respects_constraints_on_canonical_layouts(layout_path: Path) -> None:
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    actors = _sample_actors()

    placed_a, areas = place_actors(actors, layout, seed=42)
    placed_b, _ = place_actors(actors, layout, seed=42)
    placed_c, _ = place_actors(actors, layout, seed=43)

    assert len(placed_a) == len(actors)
    assert placed_a == placed_b
    assert [(p.x, p.y) for p in placed_a] != [(p.x, p.y) for p in placed_c]
    _assert_placement_invariants(placed_a, areas, tuple(layout["home"]))


def test_place_actors_samples_ground_elevation_and_rejects_unreachable_layout() -> None:
    heights = np.full((11, 11), 3.5, dtype=np.float32)
    ground = TriangulatedGrid(heights, -100.0, -100.0, 20.0)
    layout = _synthetic_layout()

    placed, areas = place_actors(_sample_actors(), layout, seed=7, ground=ground)
    _assert_placement_invariants(placed, areas)
    assert all(math.isclose(actor.z, 3.5, abs_tol=1e-5) for actor in placed)

    too_close = {
        "home": [0, 0],
        "areas": {"plazas": [{"center": [0, 0], "half_size": 8.0}]},
    }
    with pytest.raises(ValueError, match="could not place actor"):
        place_actors(_sample_actors()[:1], too_close, seed=7)


def test_build_scenario_validates_with_civilian_spec_and_runs_motion_engine(tmp_path: Path) -> None:
    layout = _synthetic_layout()
    # Add a ground height grid next to the scenario YAML via relative path.
    np.save(tmp_path / "terrain.npy", np.full((11, 11), 1.25, dtype=np.float32))
    ground_spec = {"origin_xy": [-100.0, -100.0], "cell_m": 20.0, "file": "terrain.npy"}

    placed, areas = place_actors(_sample_actors(), layout, seed=1001)
    scenario_dict = build_scenario(
        "horus_urban_p1001", 1001, placed, areas, ground_spec=ground_spec, motion_speed_m_s=1.8
    )
    scenario_path = tmp_path / "bench_scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(scenario_dict, sort_keys=False), encoding="utf-8")

    scenario = load_scenario(scenario_path)
    assert scenario.world == "horus_urban_p1001"
    # Only moving actors (route/wander) belong in civilian_life; static/idle stay static.
    by_name = {agent.model: agent for agent in scenario.agents}
    assert set(by_name) == {"moving_car", "target_dog", "walker_1"}
    assert all(agent.group == BENCH_GROUP for agent in scenario.agents)
    assert by_name["moving_car"].kind == "vehicle" and by_name["moving_car"].behavior == "route"
    assert by_name["moving_car"].mode == "once"
    assert by_name["target_dog"].kind == "animal" and by_name["target_dog"].species == "dog"
    assert by_name["target_dog"].behavior == "wander"
    assert by_name["walker_1"].kind == "pedestrian" and by_name["walker_1"].behavior == "route"
    assert all(math.isclose(agent.speed_m_s or 0.0, 1.8) for agent in scenario.agents)

    engine = MotionEngine(scenario, [BENCH_GROUP])
    p0 = engine.update(0.0)
    p1 = engine.update(2.0)
    assert set(p0) == set(p1) == {"moving_car", "target_dog", "walker_1"}
    for name in p0:
        assert math.isclose(p1[name][2], 1.25, abs_tol=1e-4)
        assert math.dist(p0[name][:2], p1[name][:2]) > 0.1


def test_vehicle_with_wander_behavior_builds_valid_vehicle_route(tmp_path: Path) -> None:
    layout = _synthetic_layout()
    actors = (Actor("roaming_truck", "horus_vehicle_pickup", "target", "pickup truck", "wander"),)
    placed, areas = place_actors(actors, layout, seed=9)
    scenario_dict = build_scenario("horus_urban_p1001", 9, placed, areas)
    scenario_path = tmp_path / "bench_scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(scenario_dict, sort_keys=False), encoding="utf-8")

    scenario = load_scenario(scenario_path)
    assert len(scenario.agents) == 1
    assert scenario.agents[0].kind == "vehicle"
    assert scenario.agents[0].behavior == "route"
    engine = MotionEngine(scenario, [BENCH_GROUP])
    assert "roaming_truck" in engine.update(1.0)


def test_indoor_world_is_actor_free(tmp_path: Path) -> None:
    instance_path = tmp_path / "inst.yaml"
    instance_path.write_text(
        yaml.safe_dump({
            "id": "indoor_bad",
            "family": "F1",
            "world": {"canonical": "horus_indoor"},
            "actors": [{
                "name": "dog_1",
                "model": "dog",
                "role": "target",
                "description": "dog",
                "behavior": "static",
            }],
            "prompt": "test",
            "expect": {"status": "done"},
            "budget_sim_s": 30,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="actor-free"):
        spawn_world("horus_indoor", instance_path, tmp_path / "out")

    empty_path = tmp_path / "inst_empty.yaml"
    empty_path.write_text(
        yaml.safe_dump({
            "id": "indoor_ok",
            "family": "F5",
            "world": {"canonical": "horus_indoor"},
            "actors": [],
            "prompt": "land",
            "expect": {"status": "done"},
            "budget_sim_s": 30,
        }),
        encoding="utf-8",
    )
    result = spawn_world("horus_indoor", empty_path, tmp_path / "out_empty")
    assert result["actors"] == []


def test_entity_factory_and_remove_request_text() -> None:
    yaw = math.pi / 2.0
    req = entity_factory_request("target_car", "horus_vehicle_hatchback_red", (30.5, -12.25, 1.5, yaw))
    assert 'sdf_filename: "model://horus_vehicle_hatchback_red"' in req
    assert 'name: "target_car"' in req
    assert "allow_renaming: false" in req
    assert "x: 30.500000 y: -12.250000 z: 1.500000" in req
    expected_q = f"z: {math.sin(yaw / 2.0):.6f} w: {math.cos(yaw / 2.0):.6f}"
    assert expected_q in req

    rm = entity_remove_request("target_car")
    assert 'name: "target_car"' in rm
    assert "type: MODEL" in rm


def test_cli_matches_run_py_arguments() -> None:
    parser = _parser()
    spawn_args = parser.parse_args([
        "spawn", "--world", "horus_urban_p1001", "--instance", "/tmp/inst.yaml",
        "--out", "/tmp/out", "--placement-seed", "100103",
    ])
    assert spawn_args.command == "spawn" and spawn_args.placement_seed == 100103

    remove_short = parser.parse_args(["remove", "--world", "horus_urban_p1001"])
    assert remove_short.command == "remove" and remove_short.instance is None and remove_short.out is None

    remove_full = parser.parse_args([
        "remove", "--world", "horus_urban_p1001", "--instance", "/tmp/inst.yaml", "--out", "/tmp/out",
    ])
    assert remove_full.command == "remove" and remove_full.out == Path("/tmp/out")
