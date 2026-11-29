#!/usr/bin/env python3
"""Spawn and remove HORUS-Bench actors in Gazebo and animate moving ones (plan section E3)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from horus.bench.catalog import load_catalog
from horus.bench.spec import Actor, Instance, load_instance
from horus.bench.worlds.gazebo import asset_bounds
from sim.scripts.bench_maps import load_ground
from sim.scripts.civilian_spec import SPECIES, load_scenario, point_in_polygon, segment_stays_in_polygon
from sim.worldgen.surface import TriangulatedGrid
from sim.worldgen.vehicles import VEHICLE_TYPES

Point = tuple[float, float]
MIN_HOME_DIST_M = 25.0
MAX_HOME_DIST_M = 60.0
MIN_SEPARATION_M = 2.0
BENCH_GROUP = "bench"
INDOOR_WORLDS = frozenset({"horus_indoor"})


@dataclass(frozen=True, slots=True)
class Area:
    """Walkable/spawnable layout region extracted from a world's ``.layout.json``."""

    name: str
    kind: str  # "square" | "circle" | "camp" | "corridor"
    polygon: tuple[Point, ...]
    center: Point
    primary: bool = True
    spine: tuple[Point, ...] = ()
    holes: tuple[tuple[Point, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class PlacedActor:
    """Deterministic initial placement for one bench actor."""

    name: str
    model: str
    role: str
    behavior: str
    x: float
    y: float
    z: float
    yaw_rad: float
    area_index: int

    def pose_7(self) -> list[float]:
        """Pose in Gazebo groundtruth [x, y, z, qx, qy, qz, qw] order."""
        return [self.x, self.y, self.z, 0.0, 0.0, math.sin(self.yaw_rad / 2.0), math.cos(self.yaw_rad / 2.0)]

    def to_record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "role": self.role,
            "behavior": self.behavior,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "yaw_rad": self.yaw_rad,
            "pose": self.pose_7(),
        }


def _square_polygon(cx: float, cy: float, half_size: float) -> tuple[Point, ...]:
    inset = min(1.0, half_size * 0.2)
    r = max(0.5, half_size - inset)
    return ((cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r))


def _circle_polygon(cx: float, cy: float, radius: float, sides: int = 16) -> tuple[Point, ...]:
    inset = min(1.0, radius * 0.2)
    r = max(0.5, radius - inset)
    return tuple(
        (cx + r * math.cos(i * math.tau / sides), cy + r * math.sin(i * math.tau / sides))
        for i in range(sides)
    )


def _segment_corridor(a: Point, b: Point, half_width: float = 2.0) -> tuple[Point, ...] | None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1.0:
        return None
    nx, ny = -dy / length * half_width, dx / length * half_width
    return (
        (a[0] - nx, a[1] - ny),
        (b[0] - nx, b[1] - ny),
        (b[0] + nx, b[1] + ny),
        (a[0] + nx, a[1] + ny),
    )


def extract_areas(layout: Mapping[str, Any]) -> list[Area]:
    """Extract spawnable areas from a canonical or procedural layout manifest."""
    raw = layout.get("areas") or {}
    areas: list[Area] = []

    for key in ("plaza", "park"):
        entries = raw.get(key + "s") or ([raw[key]] if key in raw else [])
        for idx, entry in enumerate(entries, 1):
            cx, cy = float(entry["center"][0]), float(entry["center"][1])
            half_size = float(entry["half_size"])
            areas.append(Area(f"{key}_{idx}", "square", _square_polygon(cx, cy, half_size), (cx, cy), primary=True))

    clearings = raw.get("clearings") or ([raw["clearing"]] if "clearing" in raw else [])
    for idx, entry in enumerate(clearings, 1):
        cx, cy = float(entry["center"][0]), float(entry["center"][1])
        radius = float(entry["radius"])
        areas.append(Area(f"clearing_{idx}", "circle", _circle_polygon(cx, cy, radius), (cx, cy), primary=True))

    camps = raw.get("camps") or ([raw["camp"]] if "camp" in raw else [])
    for idx, camp in enumerate(camps, 1):
        cx, cy = float(camp[0]), float(camp[1])
        areas.append(Area(f"camp_{idx}", "camp", _circle_polygon(cx, cy, 4.5, sides=12), (cx, cy), primary=False))

    trails = raw.get("trails") or ([raw["trail"]] if "trail" in raw else [])
    for t_idx, trail in enumerate(trails, 1):
        pts = [(float(p[0]), float(p[1])) for p in trail]
        for s_idx, (a, b) in enumerate(zip(pts, pts[1:]), 1):
            poly = _segment_corridor(a, b, half_width=1.8)
            if poly is not None:
                center = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
                areas.append(Area(f"trail_{t_idx}_{s_idx}", "corridor", poly, center, primary=False, spine=(a, b)))

    roads = raw.get("roads")
    bounds = layout.get("bounds")
    if isinstance(roads, Mapping) and isinstance(bounds, Mapping):
        xmin, xmax = float(bounds["x"][0]) + 4.0, float(bounds["x"][1]) - 4.0
        ymin, ymax = float(bounds["y"][0]) + 4.0, float(bounds["y"][1]) - 4.0
        for idx, rx in enumerate(roads.get("x", []), 1):
            x = float(rx)
            a, b = (x, ymin), (x, ymax)
            poly = _segment_corridor(a, b, half_width=2.5)
            if poly is not None:
                areas.append(Area(f"road_x_{idx}", "corridor", poly, (x, (ymin + ymax) / 2.0), primary=False, spine=(a, b)))
        for idx, ry in enumerate(roads.get("y", []), 1):
            y = float(ry)
            a, b = (xmin, y), (xmax, y)
            poly = _segment_corridor(a, b, half_width=2.5)
            if poly is not None:
                areas.append(Area(f"road_y_{idx}", "corridor", poly, ((xmin + xmax) / 2.0, y), primary=False, spine=(a, b)))

    return areas


def _in_bounds(point: Point, bounds: Mapping[str, Any] | None) -> bool:
    if not isinstance(bounds, Mapping):
        return True
    bx, by = bounds.get("x"), bounds.get("y")
    if not (isinstance(bx, Sequence) and isinstance(by, Sequence) and len(bx) == 2 and len(by) == 2):
        return True
    return float(bx[0]) + 1.0 <= point[0] <= float(bx[1]) - 1.0 and float(by[0]) + 1.0 <= point[1] <= float(by[1]) - 1.0


def _bbox(polygon: Sequence[Point]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), max(xs), min(ys), max(ys)


def _area_intersects_annulus(area: Area, home: Point, min_d: float, max_d: float) -> bool:
    x0, x1, y0, y1 = _bbox(area.polygon)
    # Closest point on bounding box to home gives lower bound on distance.
    cx = min(max(home[0], x0), x1)
    cy = min(max(home[1], y0), y1)
    min_possible = math.dist(home, (cx, cy))
    max_possible = max(math.dist(home, p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    return min_possible <= max_d and max_possible >= min_d


def place_actors(
    actors: Sequence[Actor],
    layout: Mapping[str, Any],
    seed: int,
    *,
    ground: TriangulatedGrid | None = None,
    min_dist_home_m: float = MIN_HOME_DIST_M,
    max_dist_home_m: float = MAX_HOME_DIST_M,
    min_separation_m: float = MIN_SEPARATION_M,
    spawn_areas: list[Area] | None = None,
) -> tuple[list[PlacedActor], list[Area]]:
    """Deterministically place actors inside layout areas, >=2 m apart, 25-60 m from home."""
    areas = extract_areas(layout) if spawn_areas is None else spawn_areas
    if not actors:
        return [], areas
    if not areas:
        raise ValueError("world layout defines no spawnable areas")

    home_raw = layout.get("home", (0.0, 0.0))
    home: Point = (float(home_raw[0]), float(home_raw[1]))
    bounds = layout.get("bounds")
    rng = random.Random(seed)

    placed: list[PlacedActor] = []
    for actor in actors:
        low = max(min_dist_home_m, actor.distance_m[0])
        high = min(max_dist_home_m, actor.distance_m[1])
        primary, secondary = [], []
        for i, area in enumerate(areas):
            if _area_intersects_annulus(area, home, low, high):
                (primary if area.primary else secondary).append(i)
        pools = [pool for pool in (primary, secondary) if pool]
        chosen: tuple[float, float, int] | None = None
        for pool in pools:
            boxes = {idx: _bbox(areas[idx].polygon) for idx in pool}
            for _ in range(4000):
                idx = rng.choice(pool)
                x0, x1, y0, y1 = boxes[idx]
                pt = (rng.uniform(x0, x1), rng.uniform(y0, y1))
                if not _in_bounds(pt, bounds):
                    continue
                d_home = math.dist(pt, home)
                if not (low <= d_home <= high):
                    continue
                if not point_in_polygon(pt, areas[idx].polygon) or any(
                    point_in_polygon(pt, hole) for hole in areas[idx].holes
                ):
                    continue
                if any(math.dist(pt, (prev.x, prev.y)) < min_separation_m for prev in placed):
                    continue
                chosen = (pt[0], pt[1], idx)
                break
            if chosen is not None:
                break
        if chosen is None:
            raise ValueError(
                f"could not place actor {actor.name!r} inside layout areas "
                f"({low:g}-{high:g} m from home, >={min_separation_m:g} m apart)"
            )
        x, y, area_idx = chosen
        z = float(ground.height(x, y)) if ground is not None else 0.0
        yaw = rng.uniform(-math.pi, math.pi)
        placed.append(PlacedActor(actor.name, actor.model, actor.role, actor.behavior, x, y, z, yaw, area_idx))
    return placed, areas


def infer_civilian_kind(model: str) -> tuple[str, dict[str, Any]]:
    """Infer strict ``civilian_spec`` kind and required kind-specific fields from a model name."""
    if model.startswith("horus_vehicle_"):
        suffix = model.removeprefix("horus_vehicle_")
        if suffix.startswith("hatchback"):
            vtype = VEHICLE_TYPES["hatchback"]
            footprint = {"length_m": vtype.length_m, "width_m": vtype.width_m}
        elif suffix in VEHICLE_TYPES:
            vtype = VEHICLE_TYPES[suffix]
            footprint = {"length_m": vtype.length_m, "width_m": vtype.width_m}
        else:
            bounds = asset_bounds(model)
            if bounds is not None:
                footprint = {
                    "length_m": max(1.0, round(bounds[3] - bounds[0], 3)),
                    "width_m": max(1.0, round(bounds[4] - bounds[1], 3)),
                }
            else:
                footprint = {"length_m": 4.4, "width_m": 1.9}
        return "vehicle", {"footprint": footprint}
    if model.startswith("horus_animal_"):
        species = model.removeprefix("horus_animal_")
        if species not in SPECIES:
            species = "dog"
        return "animal", {"species": species}
    return "pedestrian", {}


def _route_waypoints(actor: PlacedActor, area: Area, rng: random.Random, *, vehicle: bool) -> list[dict[str, float]]:
    start: Point = (actor.x, actor.y)
    if area.spine and len(area.spine) >= 2:
        a, b = area.spine[0], area.spine[-1]
        # Pick the further spine endpoint and step 10-20 m toward it inside the polygon.
        far = b if math.dist(start, b) >= math.dist(start, a) else a
        dist_far = math.dist(start, far)
        if dist_far >= 3.0:
            step = min(dist_far, 18.0 if vehicle else 12.0)
            end = (start[0] + (far[0] - start[0]) * step / dist_far, start[1] + (far[1] - start[1]) * step / dist_far)
            if segment_stays_in_polygon(start, end, area.polygon):
                return [{"x": round(start[0], 4), "y": round(start[1], 4)}, {"x": round(end[0], 4), "y": round(end[1], 4)}]

    x0, x1, y0, y1 = _bbox(area.polygon)
    best: Point | None = None
    best_dist = 0.0
    for _ in range(300):
        candidate = (rng.uniform(x0, x1), rng.uniform(y0, y1))
        d = math.dist(start, candidate)
        if d < 2.0:
            continue
        if segment_stays_in_polygon(start, candidate, area.polygon) and d > best_dist:
            best, best_dist = candidate, d
            if d >= (12.0 if vehicle else 8.0):
                break
    if best is None:
        # Fallback: step slightly along initial yaw inside polygon or small 4 m segment.
        best = (start[0] + math.cos(actor.yaw_rad) * 4.0, start[1] + math.sin(actor.yaw_rad) * 4.0)
    return [{"x": round(start[0], 4), "y": round(start[1], 4)}, {"x": round(best[0], 4), "y": round(best[1], 4)}]


def build_scenario(
    world: str,
    seed: int,
    placed: Sequence[PlacedActor],
    areas: Sequence[Area],
    *,
    ground_spec: Mapping[str, Any] | None = None,
    motion_speed_m_s: float | None = None,
) -> dict[str, Any]:
    """Build a strict ``civilian_spec`` scenario dictionary (``group: bench``) for moving actors."""
    rng = random.Random(seed ^ 0x5EEDBEEF)
    agents: list[dict[str, Any]] = []
    for actor in placed:
        if actor.behavior not in ("route", "wander"):
            continue
        kind, extras = infer_civilian_kind(actor.model)
        area = areas[actor.area_index]
        # civilian_spec supports only behavior='route' (mode 'loop'|'once') for vehicles.
        behavior = "route" if kind == "vehicle" else actor.behavior
        default_speed = 4.0 if kind == "vehicle" else 1.5 if kind == "animal" else 1.25
        speed = float(motion_speed_m_s) if motion_speed_m_s is not None else default_speed
        entry: dict[str, Any] = {
            "model": actor.name,
            "kind": kind,
            "group": BENCH_GROUP,
            "behavior": behavior,
            "speed_m_s": speed,
            "z_offset": 0.0,
            **extras,
        }
        if behavior == "wander":
            entry["area"] = [[round(p[0], 4), round(p[1], 4)] for p in area.polygon]
            entry["pause_s"] = [0.5, 2.0]
        else:
            if kind == "vehicle":
                entry["mode"] = "once"
                entry["accel_m_s2"] = 1.5
                entry["decel_m_s2"] = 2.5
                entry["turn_radius_m"] = 5.0
            else:
                entry["mode"] = "pingpong"
            entry["waypoints"] = _route_waypoints(actor, area, rng, vehicle=(kind == "vehicle"))
        agents.append(entry)

    scenario: dict[str, Any] = {
        "world": world,
        "rate_hz": 10.0,
        "seed": int(seed),
        "agents": agents,
    }
    if ground_spec is not None:
        scenario["ground"] = {
            "origin_xy": [float(ground_spec["origin_xy"][0]), float(ground_spec["origin_xy"][1])],
            "cell_m": float(ground_spec["cell_m"]),
            "file": str(ground_spec["file"]),
        }
    return scenario


def entity_factory_request(name: str, model: str, pose: tuple[float, float, float, float]) -> str:
    """Build a ``gz.msgs.EntityFactory`` protobuf-text request for ``/world/<w>/create``."""
    x, y, z, yaw = pose
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    safe_name = json.dumps(name)
    safe_uri = json.dumps(f"model://{model}")
    return (
        f"sdf_filename: {safe_uri}\n"
        f"name: {safe_name}\n"
        f"allow_renaming: false\n"
        f"pose {{\n"
        f"  position {{ x: {x:.6f} y: {y:.6f} z: {z:.6f} }}\n"
        f"  orientation {{ x: 0.0 y: 0.0 z: {qz:.6f} w: {qw:.6f} }}\n"
        f"}}\n"
    )


def entity_remove_request(name: str) -> str:
    """Build a ``gz.msgs.Entity`` protobuf-text request for ``/world/<w>/remove``."""
    return f"name: {json.dumps(name)}\ntype: MODEL\n"


def layout_path_for_world(world: str, *, root: Path = ROOT) -> Path | None:
    """Resolve the layout manifest path for a canonical or procedural Gazebo world."""
    if world in INDOOR_WORLDS:
        return None
    canonical = root / "sim" / "worlds" / f"{world}.layout.json"
    if canonical.is_file():
        return canonical
    procedural = root / "sim" / "generated" / world / f"{world}.layout.json"
    if procedural.is_file():
        return procedural
    raise FileNotFoundError(f"no layout manifest found for world {world!r} ({canonical} or {procedural})")


def _relative_ground_spec(layout_path: Path, layout: Mapping[str, Any], out_dir: Path) -> dict[str, Any] | None:
    ground = layout.get("ground")
    if ground is None:
        return None
    source_npy = (layout_path.parent / ground["file"]).resolve()
    rel_file = Path(os.path.relpath(source_npy, out_dir.resolve())).as_posix()
    return {
        "origin_xy": list(ground["origin_xy"]),
        "cell_m": float(ground["cell_m"]),
        "file": rel_file,
    }


def _gz_service(service: str, reqtype: str, req_text: str, timeout_ms: int = 5000) -> None:
    cmd = [
        "gz", "service",
        "-s", service,
        "--reqtype", reqtype,
        "--reptype", "gz.msgs.Boolean",
        "--timeout", str(timeout_ms),
        "--req", req_text,
    ]
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=max(10.0, timeout_ms / 1000.0 + 5.0), check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"gz service {service} exited {result.returncode}: {detail}")
    if "data: true" not in result.stdout:
        raise RuntimeError(f"gz service {service} returned failure: {result.stdout.strip()}")


def _state_pointer_path(world: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in world)
    return Path("/tmp") / f"horus-bench-world-{safe}.json"


def _stop_pid(pid: int | None) -> None:
    if pid is None or pid <= 0:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def spawn_world(
    world: str,
    instance_path: Path,
    out_dir: Path,
    *,
    placement_seed: int | None = None,
    layout_override: Path | None = None,
) -> dict[str, Any]:
    """Place, spawn, and optionally animate all actors declared by a bench instance."""
    instance: Instance = load_instance(instance_path)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if world in INDOOR_WORLDS or instance.world.get("canonical") in INDOOR_WORLDS:
        if instance.actors:
            raise ValueError(f"indoor world {world!r} is actor-free; cannot spawn {len(instance.actors)} actor(s)")
        return {"world": world, "seed": 0, "actors": [], "driver_pid": None}

    layout_path = layout_override.resolve() if layout_override is not None else layout_path_for_world(world)
    assert layout_path is not None
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    ground = load_ground(layout_path, layout)
    seed = (
        int(placement_seed)
        if placement_seed is not None
        else int(instance.world.get("seed", layout.get("seed", 0)))
    )
    catalog = load_catalog()
    actors = tuple(Actor(actor.name, catalog[actor.model].gazebo, actor.role, actor.description,
                         actor.behavior, actor.distance_m) for actor in instance.actors)
    placed, areas = place_actors(actors, layout, seed, ground=ground)
    ground_spec = _relative_ground_spec(layout_path, layout, out_dir)
    speed = instance.setup.get("motion_speed_m_s")
    scenario_dict = build_scenario(
        world,
        seed,
        placed,
        areas,
        ground_spec=ground_spec,
        motion_speed_m_s=float(speed) if speed is not None else None,
    )
    scenario_path = out_dir / "bench_scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(scenario_dict, sort_keys=False), encoding="utf-8")
    # Validate strictly with civilian_spec before touching Gazebo.
    load_scenario(scenario_path)

    for actor in placed:
        req = entity_factory_request(actor.name, actor.model, (actor.x, actor.y, actor.z, actor.yaw_rad))
        _gz_service(f"/world/{world}/create", "gz.msgs.EntityFactory", req)

    trace_path = out_dir / "actors.jsonl"
    trace_path.touch(exist_ok=True)
    driver_pid: int | None = None
    if scenario_dict["agents"]:
        log_path = out_dir / "civilian_life.log"
        with log_path.open("ab") as log_stream:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "sim" / "scripts" / "civilian_life.py"),
                    "--scenario",
                    str(scenario_path),
                    "--group",
                    BENCH_GROUP,
                    "--trace",
                    str(trace_path),
                ],
                cwd=ROOT,
                stdout=log_stream,
                stderr=log_stream,
                start_new_session=True,
            )
            driver_pid = proc.pid

    state = {
        "world": world,
        "seed": seed,
        "actors": [actor.to_record() for actor in placed],
        "driver_pid": driver_pid,
    }
    encoded = json.dumps(state, indent=2) + "\n"
    (out_dir / "bench_actors.json").write_text(encoded, encoding="utf-8")
    try:
        _state_pointer_path(world).write_text(encoded, encoding="utf-8")
    except OSError:
        pass
    return state


def remove_world(world: str, *, instance_path: Path | None = None, out_dir: Path | None = None) -> list[str]:
    """Stop the bench civilian driver and remove spawned actors from Gazebo."""
    state: dict[str, Any] | None = None
    candidates: list[Path] = []
    if out_dir is not None:
        candidates.append(out_dir.resolve() / "bench_actors.json")
    candidates.append(_state_pointer_path(world))
    for path in candidates:
        if path.is_file():
            state = json.loads(path.read_text(encoding="utf-8"))
            break

    actor_names: list[str] = []
    if state is not None:
        _stop_pid(state.get("driver_pid"))
        actor_names = [entry["name"] for entry in state.get("actors", []) if entry.get("name")]
    if not actor_names and instance_path is not None and instance_path.is_file():
        actor_names = [actor.name for actor in load_instance(instance_path).actors]

    removed: list[str] = []
    errors: list[str] = []
    for name in actor_names:
        try:
            _gz_service(f"/world/{world}/remove", "gz.msgs.Entity", entity_remove_request(name))
            removed.append(name)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    pointer = _state_pointer_path(world)
    pointer.unlink(missing_ok=True)
    if errors:
        raise RuntimeError("failed to remove bench actors: " + "; ".join(errors))
    return removed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    spawn = sub.add_parser("spawn", help="place, create and optionally animate bench actors")
    spawn.add_argument("--world", required=True)
    spawn.add_argument("--instance", required=True, type=Path)
    spawn.add_argument("--out", required=True, type=Path)
    spawn.add_argument("--placement-seed", type=int, default=None)
    spawn.add_argument("--layout", type=Path, default=None)

    remove = sub.add_parser("remove", help="stop the bench driver and remove bench actors")
    remove.add_argument("--world", required=True)
    remove.add_argument("--instance", type=Path, default=None)
    remove.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "spawn":
            spawn_world(
                args.world,
                args.instance,
                args.out,
                placement_seed=args.placement_seed,
                layout_override=args.layout,
            )
        else:
            remove_world(args.world, instance_path=args.instance, out_dir=args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"bench_world: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
