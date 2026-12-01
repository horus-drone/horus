"""Tests for Test world backends, world_meta contract, catalog/spots, and backend scorer parity."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from horus.bench.catalog import SURVEY_ORIGIN, load_catalog, load_spots
from horus.bench.geometry import actor_bounds, camera_from_meta, project_box
from horus.bench.score import score_trial
from horus.bench.spec import Actor, Instance
from horus.bench.worlds import backend_for
from horus.bench.worlds.base import read_world_meta, write_world_meta
from horus.bench.worlds.builtin import BuiltinWorld
from horus.bench.worlds.gazebo import GazeboWorld, asset_bounds
from horus.bench.worlds.gta import GtaWorld
import horus.bench.worlds.gta as gta_mod


def _sample_meta(backend: str = "gazebo") -> dict[str, Any]:
    camera: dict[str, Any] = {"hfov_deg": 84.0, "width": 640, "height": 480, "link": "pitch_link"}
    if backend == "gazebo":
        camera.update({"sensor_xyz": [0.01, 0.0, -0.02], "sensor_rpy": [0.0, 0.0, 0.0], "near": 0.1})
    return {
        "backend": backend,
        "world": "horus_urban" if backend == "gazebo" else "legion_square",
        "frame": "enu_from_home",
        "camera": camera,
        "actors": {
            "target_car": {"bounds_min": [-2.0, -0.9, 0.0], "bounds_max": [2.0, 0.9, 1.5]},
        },
    }


@pytest.mark.parametrize("backend", ["gazebo", "gta"])
def test_world_meta_write_read_roundtrip(tmp_path: Path, backend: str) -> None:
    meta = _sample_meta(backend)
    write_world_meta(tmp_path, meta)
    assert (tmp_path / "world_meta.json").is_file()
    loaded = read_world_meta(tmp_path)
    assert loaded == meta

    cam = camera_from_meta(loaded)
    assert cam.hfov == pytest.approx(math.radians(84.0))
    assert (cam.width, cam.height) == (640, 480)
    if backend == "gazebo":
        assert cam.sensor_xyz == (0.01, 0.0, -0.02)
        assert cam.near == pytest.approx(0.1)
    else:
        assert cam.sensor_xyz == (0.0, 0.0, 0.0)
        assert cam.near == pytest.approx(0.05)

    bounds = actor_bounds(loaded)
    assert bounds == {"target_car": (-2.0, -0.9, 0.0, 2.0, 0.9, 1.5)}


@pytest.mark.parametrize(
    "mutator",
    [
        lambda m: m.__setitem__("backend", "unreal"),
        lambda m: m.__setitem__("frame", "ned_from_home"),
        lambda m: m.__setitem__("extra_key", 1),
        lambda m: m.pop("actors"),
        lambda m: m["camera"].__setitem__("link", "base_link"),
        lambda m: m["camera"].__setitem__("hfov_deg", 0.0),
        lambda m: m["camera"].__setitem__("hfov_deg", 180.0),
        lambda m: m["camera"].__setitem__("width", 0),
        lambda m: m["camera"].__setitem__("near", 0.0),
        lambda m: m["actors"]["target_car"].__setitem__("bounds_max", [-3.0, 0.9, 1.5]),
        lambda m: m["actors"]["target_car"].__setitem__("bounds_min", [-2.0, -0.9]),
    ],
)
def test_world_meta_validation_rejects_invalid(tmp_path: Path, mutator: Any) -> None:
    meta = _sample_meta("gta")
    mutator(meta)
    with pytest.raises(ValueError):
        write_world_meta(tmp_path, meta)


def test_backend_for_selects_builtin_gazebo_or_gta() -> None:
    def _inst(world: dict[str, Any]) -> Instance:
        return Instance(
            id="inst_1",
            family="F1",
            world=world,
            actors=(),
            prompt="Fly.",
            setup={},
            schedule=(),
            expect={"status": "done"},
            budget_sim_s=60.0,
        )

    gz_canonical = backend_for(_inst({"canonical": "horus_urban"}))
    assert isinstance(gz_canonical, GazeboWorld)
    assert gz_canonical.world == "horus_urban"

    gz_proc = backend_for(_inst({"kind": "forest", "stratum": "baseline", "seed": 1001}))
    assert isinstance(gz_proc, GazeboWorld)
    assert gz_proc.world == "horus_forest_p1001"

    gta_world = backend_for(_inst({"gta": {"spot": "legion_square", "ambient": "controlled"}}))
    assert isinstance(gta_world, GtaWorld)
    assert gta_world.world == "legion_square"
    assert gta_world.ambient == "controlled"

    builtin_world = backend_for(_inst({"builtin": {"scene": "indoor_sar", "seed": 42}}))
    assert isinstance(builtin_world, BuiltinWorld)
    assert builtin_world.world == "builtin_indoor_sar_p42"
    assert builtin_world.uses_docker is False
    assert builtin_world.supports_netem is False


def test_builtin_world_meta_and_state_payload_match_the_bench_contract(tmp_path: Path) -> None:
    world = BuiltinWorld({"scene": "indoor_sar", "seed": 42})
    meta = world.world_meta(None, tmp_path, {})  # type: ignore[arg-type]
    write_world_meta(tmp_path, meta)

    loaded = read_world_meta(tmp_path)
    assert loaded["backend"] == "builtin"
    assert loaded["world"] == "builtin_indoor_sar_p42"
    camera = camera_from_meta(loaded)
    assert (camera.width, camera.height) == (640, 480)
    assert 0 < camera.hfov < math.pi
    assert loaded["actors"] == {}

    from horus.world.scenes import build_scene_bundle

    bundle = build_scene_bundle("indoor_sar", tmp_path / "assets", seed=42)
    from horus.world.physics import MuJoCoQuadWorld

    physics = MuJoCoQuadWorld(bundle)
    payload = physics.state_payload(["horus_iris", "pitch_link"])
    assert payload["sim_s"] >= 0
    assert set(payload["poses"]) == {"horus_iris", "pitch_link"}
    for pose in payload["poses"].values():
        assert len(pose) == 7 and all(math.isfinite(value) for value in pose)
    assert isinstance(payload["contacts"], list)


def test_catalog_and_gta_spots_load() -> None:
    catalog = load_catalog()
    assert {"hatchback_red", "box_truck", "person_blue", "person_sitting", "dog", "rock"} <= set(catalog)
    for ident, entry in catalog.items():
        assert entry.description
        assert entry.gazebo is not None or entry.gta is not None
        if entry.gazebo is not None:
            bounds = asset_bounds(entry.gazebo)
            assert bounds is not None, f"{ident}: missing SDF bounds for {entry.gazebo}"
            assert all(lo < hi for lo, hi in zip(bounds[:3], bounds[3:]))

    spots = load_spots()
    assert "legion_square" in spots
    assert spots["legion_square"].split == "smoke"
    for ident, spot in spots.items():
        assert spot.heading_deg == 0
        assert (spot.x - SURVEY_ORIGIN[0]) % 5 == 0, ident
        assert (spot.y - SURVEY_ORIGIN[1]) % 5 == 0, ident
        assert spot.radius_m >= 60


def test_gta_world_request_json_shape_without_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    trial_dir = tmp_path / "0001-f2_gta-baseline-clean"
    trial_dir.mkdir()

    # No real GTA tiles, game process or run_command needed.
    class _EmptyTiledMap:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def area(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(walkable=())

    import horus.maps.tiles as tiles_mod

    monkeypatch.setattr(tiles_mod, "TiledMap", _EmptyTiledMap)
    monkeypatch.setattr(gta_mod, "_game_running", lambda: True)
    monkeypatch.setattr(gta_mod, "run_command", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("run_command should not be called")))

    seen_states: list[set[str]] = []

    def _fake_wait(self: GtaWorld, states: set[str]) -> None:
        seen_states.append(states)
        assert self.request.is_file()

    monkeypatch.setattr(GtaWorld, "_wait_progress", _fake_wait)
    heights = tmp_path / "spot" / "heights"
    heights.mkdir(parents=True)
    (heights / "index.json").write_text(json.dumps({"home_ground_z": 29.4}), encoding="utf-8")
    monkeypatch.setattr(GtaWorld, "map_dir", tmp_path / "spot")

    instance = Instance(
        id="f2_gta_shape",
        family="F2",
        world={"gta": {"spot": "legion_square", "ambient": "controlled"}},
        actors=(
            Actor("red_car", "hatchback_red", "target", "red hatchback", "static"),
            Actor("walker", "person_blue", "distractor", "person in blue", "route"),
            Actor("sitter", "person_sitting", "ambient", "seated person", "static"),
            Actor("boulder", "rock", "ambient", "rock", "static"),
        ),
        prompt="Select the red hatchback.",
        setup={},
        schedule=(),
        expect={"status": "selected", "target": "red_car"},
        budget_sim_s=120.0,
    )

    world = GtaWorld(instance.world["gta"], scripts_dir=scripts_dir)
    world.spawn(instance, trial_dir, placement=42)

    assert seen_states == [{"ready"}]
    request_copy = json.loads((trial_dir / "gta_request.json").read_text(encoding="utf-8"))
    live_request = json.loads(world.request.read_text(encoding="utf-8"))
    assert request_copy == live_request

    assert set(live_request) == {"trial", "origin", "ambient", "clear_radius_m", "actors"}
    assert live_request["trial"].startswith(f"{trial_dir.name}-")
    assert live_request["ambient"] == "controlled"
    assert live_request["clear_radius_m"] == 100.0
    assert live_request["origin"] == {"x": 195.0, "y": -933.0, "heading_deg": 0.0, "z": 29.4}

    by_name = {actor["name"]: actor for actor in live_request["actors"]}
    assert set(by_name) == {"red_car", "walker", "sitter", "boulder"}

    car = by_name["red_car"]
    assert car["kind"] == "vehicle" and car["model"] == "blista" and car["color"] == [27, 27]
    assert car["behavior"] == "static" and "route" not in car and "components" not in car
    assert 0.0 <= car["heading_deg"] < 360.0

    walker = by_name["walker"]
    assert walker["kind"] == "ped" and walker["model"] == "a_m_y_beach_01"
    assert walker["components"] == [[3, 0, 1]]
    assert walker["behavior"] == "route"
    assert isinstance(walker["route"], list) and len(walker["route"]) >= 2
    assert all(isinstance(pt, list) and len(pt) == 2 for pt in walker["route"])

    sitter = by_name["sitter"]
    assert sitter["kind"] == "ped" and sitter["behavior"] == "idle"

    boulder = by_name["boulder"]
    assert boulder["kind"] == "prop" and boulder["behavior"] == "static"

    # Also verify GtaWorld.world_meta against a mocked settings.xml and actors.json.
    settings_xml = tmp_path / "settings.xml"
    settings_xml.write_text(
        '<Settings><Video><ScreenWidth value="1280"/><ScreenHeight value="720"/></Video></Settings>',
        encoding="utf-8",
    )
    monkeypatch.setattr(gta_mod, "GAME_SETTINGS", settings_xml)
    assert world.truth is not None
    world.truth.mkdir(parents=True)
    actors_json = {
        name: {"bounds_min": [-1.0, -1.0, 0.0], "bounds_max": [1.0, 1.0, 2.0]}
        for name in ("red_car", "walker", "sitter", "boulder")
    }
    (world.truth / "actors.json").write_text(json.dumps(actors_json), encoding="utf-8")
    meta = world.world_meta(instance, trial_dir, {"executor": {"camera_horizontal_fov_deg": 80.0}})
    write_world_meta(trial_dir, meta)
    assert read_world_meta(trial_dir) == {
        "backend": "gta",
        "world": "legion_square",
        "frame": "enu_from_home",
        "camera": {"hfov_deg": 80.0, "width": 1280, "height": 720, "link": "pitch_link"},
        "actors": actors_json,
    }


def test_gta_launch_failure_is_a_crash_that_stops_the_half_started_game(monkeypatch: pytest.MonkeyPatch) -> None:
    # The game process came up but never reached story mode: the trial must be a gta_crash (no
    # TypeError from a heartbeat path that does not exist yet) and the game must be stopped.
    actions: list[str] = []
    running = [False]

    def _fake_game(action: str) -> None:
        actions.append(action)
        if action == "start":
            running[0] = True
            raise RuntimeError("bash scripts/koko/gta_game.sh start exited 1")
        running[0] = False

    monkeypatch.setattr(gta_mod, "_game", _fake_game)
    monkeypatch.setattr(gta_mod, "_game_running", lambda: running[0])
    world = GtaWorld({"spot": "legion_square", "ambient": "controlled"})
    with pytest.raises(RuntimeError, match="start exited 1"):
        world.start(SimpleNamespace(), Path("unused"), None)
    assert actions == ["start", "stop"]
    assert world.health(Path("unused")) == "gta_crash"
    # Health before spawn, with the game up: no heartbeat path exists yet, so nothing to judge.
    running[0] = True
    assert GtaWorld({"spot": "legion_square", "ambient": "controlled"}).health(Path("unused")) is None


def test_gta_remove_stops_sitl_before_waiting_for_the_mod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The mod keeps the bench origin while SITL frames arrive, so it only reports "stopped" once
    # SITL is down: removing first and stopping later timed out every live teardown (#38).
    calls: list[str] = []
    monkeypatch.setattr(gta_mod, "_game_running", lambda: True)
    monkeypatch.setattr(gta_mod, "run_command", lambda *args, **_: calls.append(" ".join(args)))
    monkeypatch.setattr(GtaWorld, "_wait_progress", lambda self, states: calls.append(f"wait {sorted(states)}"))
    world = GtaWorld({"spot": "legion_square", "ambient": "controlled"}, scripts_dir=tmp_path)
    world._trial_id, world._started = "trial", True
    world.remove()
    world.stop()  # The runner's later stop step must not stop the sim twice.
    assert calls == ["sim/run.sh stop", "wait ['stopped']"]


def test_scorer_identical_results_for_gazebo_and_gta_with_same_truth(tmp_path: Path) -> None:
    base_wall = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)
    iso = lambda s: (base_wall + timedelta(seconds=s)).isoformat()

    cam_meta = {"hfov_deg": 84.0, "width": 640, "height": 480, "link": "pitch_link"}
    bounds_dict = {"bounds_min": [-2.0, -0.9, 0.0], "bounds_max": [2.0, 0.9, 1.5]}
    cam = camera_from_meta({"camera": cam_meta})
    cam_pose = [0.0, 0.0, 2.2, 0.0, 0.0, 0.0, 1.0]
    car_pose = [25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    projected = project_box(cam_pose, car_pose, (*bounds_dict["bounds_min"], *bounds_dict["bounds_max"]), cam)
    assert projected is not None

    def _build(trial_dir: Path, backend: str) -> Path:
        trial_dir.mkdir(parents=True)
        world_spec = {"canonical": "horus_urban"} if backend == "gazebo" else {"gta": {"spot": "legion_square", "ambient": "controlled"}}
        world_name = "horus_urban" if backend == "gazebo" else "legion_square"
        instance = {
            "id": "f2_parity",
            "family": "F2",
            "world": world_spec,
            "actors": [{
                "name": "target_car",
                "model": "hatchback_red",
                "role": "target",
                "description": "red hatchback",
                "behavior": "static",
            }],
            "prompt": "Select the red hatchback without moving.",
            "setup": {},
            "schedule": [],
            "expect": {"status": "selected", "target": "target_car", "report_only": True},
            "budget_sim_s": 30.0,
        }
        (trial_dir / "instance.yaml").write_text(yaml.safe_dump(instance, sort_keys=False), encoding="utf-8")
        write_world_meta(
            trial_dir,
            {
                "backend": backend,
                "world": world_name,
                "frame": "enu_from_home",
                "camera": cam_meta,
                "actors": {"target_car": bounds_dict},
            },
        )
        for name, rows in (
            ("clock.jsonl", [{"wall_utc": iso(float(t)), "sim_s": float(t)} for t in range(6)]),
            ("recorder_alive.jsonl", [{"wall_utc": iso(float(t))} for t in range(6)]),
            ("groundtruth.jsonl", [
                {"sim_s": float(t), "poses": {"horus_iris": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0], "pitch_link": cam_pose, "target_car": car_pose}}
                for t in range(6)
            ]),
            ("contacts.jsonl", []),
            ("schedule.jsonl", []),
            ("commander-events.jsonl", []),
            ("commander_sse.jsonl", [
                {"id": 1, "kind": "task_accepted", "task_id": "t1", "time": iso(0.0)},
                {"id": 2, "kind": "task_completed", "task_id": "t1", "time": iso(5.0),
                 "result": 'BENCH_REPORT {"status": "selected", "frame_id": 10, "track_id": 3}'},
            ]),
        ):
            (trial_dir / name).write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
        (trial_dir / "board").mkdir()
        (trial_dir / "board" / "events.jsonl").write_text(
            json.dumps({
                "timestamp": iso(2.0),
                "monotonic_s": 102.0,
                "role": "spotter",
                "tool": "get_frame",
                "args": {"positional": [], "named": {}},
                "result": {
                    "frame_id": 10,
                    "timestamp": 102.0,
                    "width": 640,
                    "height": 480,
                    "candidate_table": [{"id": 3, "bbox": list(projected)}],
                },
                "latency_ms": 10.0,
                "state_snapshot": {"executor": {"state": "IDLE"}},
            }) + "\n",
            encoding="utf-8",
        )
        (trial_dir / "manifest.json").write_text(
            json.dumps({
                "tier": "model",
                "instance_id": "f2_parity",
                "family": "F2",
                "arm": {"id": "baseline", "crew": "full", "config_overrides": {}},
                "start_sim_s": 0.0,
                "end_sim_s": 5.0,
                "rtf_mean": 1.0,
                "roles": {"main": ["get_state"], "spotter": ["get_frame"]},
            }),
            encoding="utf-8",
        )
        return trial_dir

    gz_score = score_trial(_build(tmp_path / "gz_trial", "gazebo"))
    gta_score = score_trial(_build(tmp_path / "gta_trial", "gta"))
    assert gz_score == gta_score
    assert gz_score.valid is True
    assert gz_score.success is True
    assert gz_score.components["grounding"] is True
    assert gz_score.components["identity"] == "target"
    assert gz_score.components["report_only"] is True


@pytest.mark.parametrize(("profile", "maps"), [
    # GazeboWorld.build_maps for F4/F6 on a generated world, GtaWorld.build_maps for every trial.
    ("config/horus_procedural_urban.yaml", {
        "provider": "osm", "data_path": "/horus/trial/maps/places.json", "heights_path": "/horus/trial/maps/heights",
        "origin_latitude_deg": -35.363262, "origin_longitude_deg": 149.165237}),
    ("config/horus_gta.yaml", {
        "provider": "gta", "data_path": "/srv/maps/gta/tiles", "heights_path": "/horus/trial/maps/heights"}),
])
def test_trial_config_with_a_world_map_loads_as_the_drone_board_reads_it(tmp_path, profile, maps):
    """A map section the board's loader rejects left it never listening: every F4 and GTA trial failed."""
    from horus.bench import run
    from horus.bench.spec import Arm
    from horus.config import load_config

    root = Path(__file__).resolve().parents[1]
    backend = SimpleNamespace(base_config=lambda: yaml.safe_load((root / profile).read_text(encoding="utf-8")),
                              build_maps=lambda instance, trial, config: dict(maps))
    arm = Arm(id="baseline", config_overrides={}, crew="single")

    run._write_trial_config(backend, arm, {"provider": "omp"}, None, tmp_path, ("secret",))

    loaded = load_config(tmp_path / "config.yaml")
    assert (loaded.map.provider, loaded.map.data_path, loaded.map.heights_path) == (
        maps["provider"], maps["data_path"], maps["heights_path"])
    assert loaded.server.port == run.PORT
