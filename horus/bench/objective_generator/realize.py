"""Deterministic seed realization: shuffle exact positions, moving starts, and nearby actors."""

from __future__ import annotations

import math
import random
from typing import Sequence

from .geo import TerrainOracle
from .schema import (
    LookAlikeSpec,
    MissionSpec,
    ObjectiveSpec,
    PlacedActorRecord,
    SeededMission,
)

MIN_HOME_CLEARANCE_M = 6.0
MIN_ACTOR_SEPARATION_M = 3.0
MAX_SAMPLE_ATTEMPTS = 120


def _sample_point_in_ring(rng: random.Random, min_r: float, max_r: float) -> tuple[float, float]:
    angle = rng.uniform(0.0, math.tau)
    radius = math.sqrt(rng.uniform(min_r * min_r, max_r * max_r))
    return radius * math.cos(angle), radius * math.sin(angle)


def _sample_point_near(
    rng: random.Random,
    center_n: float,
    center_e: float,
    min_r: float,
    max_r: float,
) -> tuple[float, float]:
    dn, de = _sample_point_in_ring(rng, min_r, max_r)
    return center_n + dn, center_e + de


def _within_radius(north_m: float, east_m: float, radius_m: float) -> bool:
    return math.hypot(north_m, east_m) <= radius_m - 2.0


def _far_enough(
    north_m: float,
    east_m: float,
    existing: Sequence[tuple[float, float]],
    *,
    min_sep_m: float = MIN_ACTOR_SEPARATION_M,
) -> bool:
    if math.hypot(north_m, east_m) < MIN_HOME_CLEARANCE_M:
        return False
    return all(math.hypot(north_m - n, east_m - e) >= min_sep_m for n, e in existing)


def _build_route(
    rng: random.Random,
    start_n: float,
    start_e: float,
    *,
    is_vehicle: bool,
    mission: MissionSpec,
    terrain: TerrainOracle,
) -> tuple[tuple[float, float], ...]:
    """Generate 3-4 deterministic route waypoints staying on solid ground within mission radius."""
    step_lo, step_hi = (14.0, 28.0) if is_vehicle else (8.0, 18.0)
    count = rng.randint(3, 4)
    waypoints: list[tuple[float, float]] = []
    cur_n, cur_e = start_n, start_e
    base_heading = rng.uniform(0.0, math.tau)
    place = mission.place
    for idx in range(count):
        chosen: tuple[float, float] | None = None
        for attempt in range(36):
            angle = base_heading + (idx * 0.7) + rng.uniform(-0.9, 0.9) + attempt * 0.35
            step = rng.uniform(step_lo, step_hi)
            cand_n = cur_n + step * math.cos(angle)
            cand_e = cur_e + step * math.sin(angle)
            if not _within_radius(cand_n, cand_e, place.radius_m):
                continue
            if math.hypot(cand_n, cand_e) < MIN_HOME_CLEARANCE_M:
                continue
            ok, _ = terrain.is_placeable(cand_n, cand_e, place.x, place.y, place.heading_deg)
            if ok:
                chosen = (cand_n, cand_e)
                break
        if chosen is None:
            # Fall back to nudging toward origin if outer boundary was tight.
            dist_home = math.hypot(cur_n, cur_e) or 1.0
            cand_n = cur_n - (cur_n / dist_home) * min(step_lo, dist_home * 0.4)
            cand_e = cur_e - (cur_e / dist_home) * min(step_lo, dist_home * 0.4)
            chosen = (cand_n, cand_e)
        waypoints.append(chosen)
        cur_n, cur_e = chosen
    # Close back near start so long runs keep moving cleanly inside the mission zone.
    waypoints.append((start_n, start_e))
    return tuple(waypoints)


def _place_objective(
    obj: ObjectiveSpec,
    rng: random.Random,
    occupied: list[tuple[float, float]],
    mission: MissionSpec,
    terrain: TerrainOracle,
) -> PlacedActorRecord:
    place = mission.place
    max_r = min(obj.distance_m[1], place.radius_m - 2.0)
    min_r = min(obj.distance_m[0], max(MIN_HOME_CLEARANCE_M, max_r - 2.0))
    chosen: tuple[float, float, float | None] | None = None

    for _ in range(MAX_SAMPLE_ATTEMPTS):
        if obj.placement_hint is not None:
            if obj.placement_hint.jitter_m <= 0:
                cand_n, cand_e = obj.placement_hint.north_m, obj.placement_hint.east_m
            else:
                cand_n, cand_e = _sample_point_near(
                    rng,
                    obj.placement_hint.north_m,
                    obj.placement_hint.east_m,
                    0.0,
                    obj.placement_hint.jitter_m,
                )
        else:
            cand_n, cand_e = _sample_point_in_ring(rng, min_r, max_r)
        if not _within_radius(cand_n, cand_e, place.radius_m):
            continue
        if not _far_enough(cand_n, cand_e, occupied):
            continue
        ok, cls = terrain.is_placeable(cand_n, cand_e, place.x, place.y, place.heading_deg)
        if ok:
            chosen = (cand_n, cand_e, cls.ground_up_m)
            break

    if chosen is None:
        raise ValueError(
            f"could not place objective {obj.id!r} on solid ground within radius {place.radius_m:g} m"
        )

    north_m, east_m, ground_up_m = chosen
    occupied.append((north_m, east_m))
    heading_deg = rng.uniform(0.0, 360.0)
    route: tuple[tuple[float, float], ...] = ()
    if obj.motion == "route":
        route = _build_route(
            rng,
            north_m,
            east_m,
            is_vehicle=obj.actor.kind == "vehicle",
            mission=mission,
            terrain=terrain,
        )
        # Seed also shuffles where a moving objective starts along its route loop.
        if len(route) >= 2:
            shift = rng.randrange(len(route))
            route = route[shift:] + route[:shift]
            north_m, east_m = route[0]
            route = route[1:] + (route[0],)
    return PlacedActorRecord(
        id=obj.id,
        role="objective",
        description=obj.description,
        actor=obj.actor,
        motion=obj.motion,
        north_m=north_m,
        east_m=east_m,
        heading_deg=heading_deg,
        route=route,
        ground_up_m=ground_up_m,
    )


def _place_look_alike(
    la: LookAlikeSpec,
    rng: random.Random,
    occupied: list[tuple[float, float]],
    placed_objectives: dict[str, PlacedActorRecord],
    mission: MissionSpec,
    terrain: TerrainOracle,
) -> PlacedActorRecord:
    place = mission.place
    anchor = placed_objectives.get(la.near_objective) if la.near_objective else None
    max_r = min(la.distance_m[1], place.radius_m - 2.0)
    min_r = min(la.distance_m[0], max(MIN_HOME_CLEARANCE_M, max_r - 2.0))
    chosen: tuple[float, float, float | None] | None = None

    for attempt in range(MAX_SAMPLE_ATTEMPTS):
        if anchor is not None and attempt < MAX_SAMPLE_ATTEMPTS * 3 // 4:
            cand_n, cand_e = _sample_point_near(
                rng,
                anchor.north_m,
                anchor.east_m,
                la.near_distance_m[0],
                la.near_distance_m[1],
            )
        else:
            cand_n, cand_e = _sample_point_in_ring(rng, min_r, max_r)
        if not _within_radius(cand_n, cand_e, place.radius_m):
            continue
        if not _far_enough(cand_n, cand_e, occupied):
            continue
        ok, cls = terrain.is_placeable(cand_n, cand_e, place.x, place.y, place.heading_deg)
        if ok:
            chosen = (cand_n, cand_e, cls.ground_up_m)
            break

    if chosen is None:
        raise ValueError(
            f"could not place look-alike {la.id!r} on solid ground within radius {place.radius_m:g} m"
        )

    north_m, east_m, ground_up_m = chosen
    occupied.append((north_m, east_m))
    heading_deg = rng.uniform(0.0, 360.0)
    route: tuple[tuple[float, float], ...] = ()
    if la.motion == "route":
        route = _build_route(
            rng,
            north_m,
            east_m,
            is_vehicle=la.actor.kind == "vehicle",
            mission=mission,
            terrain=terrain,
        )
    return PlacedActorRecord(
        id=la.id,
        role="look_alike",
        description=la.description,
        actor=la.actor,
        motion=la.motion,
        north_m=north_m,
        east_m=east_m,
        heading_deg=heading_deg,
        route=route,
        near_objective=la.near_objective,
        ground_up_m=ground_up_m,
    )


def realize_mission(
    mission: MissionSpec,
    seed: int,
    *,
    terrain: TerrainOracle | None = None,
) -> SeededMission:
    """Deterministically realize a mission for one integer seed.

    The same mission + seed always produces the exact same actor coordinates, headings, and routes.
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    oracle = terrain if terrain is not None else TerrainOracle(None)
    rng = random.Random(seed)
    occupied: list[tuple[float, float]] = []

    placed_objs: list[PlacedActorRecord] = []
    obj_index: dict[str, PlacedActorRecord] = {}
    # Deterministic order independent of hash randomization.
    for obj in mission.objectives:
        rec = _place_objective(obj, rng, occupied, mission, oracle)
        placed_objs.append(rec)
        obj_index[rec.id] = rec

    # Shuffle look-alike placement order with the seed so nearby distractors vary across seeds.
    la_order = list(mission.look_alikes)
    rng.shuffle(la_order)
    placed_las_by_id: dict[str, PlacedActorRecord] = {}
    for la in la_order:
        rec = _place_look_alike(la, rng, occupied, obj_index, mission, oracle)
        placed_las_by_id[rec.id] = rec
    placed_las = tuple(placed_las_by_id[la.id] for la in mission.look_alikes)

    return SeededMission(
        mission=mission,
        seed=seed,
        objectives=tuple(placed_objs),
        look_alikes=placed_las,
        terrain_source=oracle.source,
    )
