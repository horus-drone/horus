"""Routes over the height map (horus.maps.route) on synthetic 5 m height maps."""

from __future__ import annotations

import math

import pytest

from horus.maps.heights import HeightMap
from horus.maps.route import RouteError, plan_route, verify_route
from tests.fakes import write_height_map

# Tiles x (east) and y (north) -1..1: NED -250..500 m both ways is surveyed, everything else unknown.
TILES = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]


def _heights(tmp_path, top, tiles=TILES) -> HeightMap:
    return HeightMap(write_height_map(tmp_path / "heights", top, tiles))


def _box(n0, n1, e0, e1, height):
    """``top`` with a block over north [n0, n1), east [e0, e1) and ground elsewhere."""
    return lambda n, e: height if n0 <= n < n1 and e0 <= e < e1 else 0.0


def _corridor_top(heights, a, b, radius):
    """Highest top of the cells whose square comes within ``radius`` of segment a-b, found by
    sampling the segment every 0.1 m (independent of horus.maps.heights' corridor geometry; cells
    only touched by the sampling error are left out). ``None`` when one of them is unknown."""
    steps = max(1, math.ceil(math.dist(a, b) / 0.1))
    reach = radius - 0.06
    cell = heights.cell_m
    top = -math.inf
    seen = set()
    for k in range(steps + 1):
        n = a[0] + (b[0] - a[0]) * k / steps
        e = a[1] + (b[1] - a[1]) * k / steps
        for row in range(math.floor((n - radius) / cell), math.floor((n + radius) / cell) + 1):
            for col in range(math.floor((e - radius) / cell), math.floor((e + radius) / cell) + 1):
                if (row, col) in seen:
                    continue
                dn = max(row * cell - n, 0.0, n - (row + 1) * cell)
                de = max(col * cell - e, 0.0, e - (col + 1) * cell)
                if math.hypot(dn, de) > reach:
                    continue
                seen.add((row, col))
                up = heights.top_up_m((row + 0.5) * cell, (col + 0.5) * cell)
                if up is None:
                    return None
                top = max(top, up)
    return top


def _assert_flyable(heights, route, start, goal, margin=5.0, vertical=5.0):
    """The route starts above the vehicle, ends at the goal, and every leg clears every top within
    the horizontal margin by the vertical margin (checked here independently of verify_route)."""
    points = route.waypoints
    assert points[0][:2] == pytest.approx(start[:2], abs=0.05)
    assert points[-1][:2] == pytest.approx(goal, abs=0.05)
    assert verify_route(heights, points, margin, vertical) == pytest.approx(route.smallest_clearance_m)
    assert route.smallest_clearance_m >= vertical
    for a, b in zip(points, points[1:]):
        top = _corridor_top(heights, a[:2], b[:2], margin)
        assert top is not None and top <= min(a[2], b[2]) - vertical, (a, b, top)
        # A leg changes altitude only in place (a vertical climb or descent).
        assert a[2] == b[2] or a[:2] == b[:2], (a, b)
    # Several layers climbed in one place are one vertical leg.
    assert not any(a[:2] == b[:2] == c[:2] for a, b, c in zip(points, points[1:], points[2:]))
    expected = sum(math.dist(p, q) for p, q in zip((start, *points), points))
    assert route.length_m == pytest.approx(expected)
    assert route.height_map_version == heights.version


def test_a_wall_forces_a_detour_around_its_end(tmp_path):
    heights = _heights(tmp_path, _box(-200, 400, 100, 105, 30.0))
    start, goal = (0.0, 0.0, 20.0), (0.0, 200.0)

    with pytest.raises(RouteError, match="leg 1"):
        verify_route(heights, [(0.0, 0.0, 20.0), (0.0, 200.0, 20.0)], 5.0, 5.0)
    route = plan_route(heights, start, goal, altitude_m=20.0)

    _assert_flyable(heights, route, start, goal)
    assert all(u == 20.0 for _, _, u in route.waypoints)
    # Around the wall's south end (north -200) or north end (400), not through it.
    assert any(n < -200.0 or n > 400.0 for n, _, _ in route.waypoints)
    assert route.length_m > 400.0
    # Simplified by line of sight: a few waypoints, not one per 5 m cell.
    assert len(route.waypoints) <= 5


def _wall_with_gap(gap_m):
    """A 30 m wall across the whole surveyed area at east 100..105, open at north 0..gap_m."""
    return lambda n, e: 30.0 if 100 <= e < 105 and not 0 <= n < gap_m else 0.0


def test_a_gap_is_used_only_when_wider_than_twice_the_margin(tmp_path):
    start, goal = (0.0, 0.0, 20.0), (0.0, 200.0)
    wide = _heights(tmp_path / "wide", _wall_with_gap(15.0))
    route = plan_route(wide, start, goal, altitude_m=20.0)
    _assert_flyable(wide, route, start, goal)
    assert route.length_m < 205.0  # straight through the gap

    narrow = _heights(tmp_path / "narrow", _wall_with_gap(10.0))  # exactly twice the 5 m margin
    with pytest.raises(RouteError, match=r"no route within the search box .* at 20\.0 m with 5 m horizontal margin"):
        plan_route(narrow, start, goal, altitude_m=20.0)
    # With a 2 m margin the same 10 m gap is wide enough.
    route = plan_route(narrow, start, goal, altitude_m=20.0, horizontal_margin_m=2.0)
    _assert_flyable(narrow, route, start, goal, margin=2.0)


def test_a_blocked_start_or_goal_is_refused_with_the_reason(tmp_path):
    heights = _heights(tmp_path, _box(50, 70, 50, 70, 40.0))

    with pytest.raises(RouteError, match=r"start \(60\.0, 60\.0\) is blocked at 20\.0 m: the highest top within 5 m is 40\.0 m up"):
        plan_route(heights, (60.0, 60.0, 20.0), (0.0, 0.0), altitude_m=20.0)
    with pytest.raises(RouteError, match=r"goal \(60\.0, 60\.0\) is blocked at 20\.0 m"):
        plan_route(heights, (0.0, 0.0, 20.0), (60.0, 60.0), altitude_m=20.0)
    # 3 m from the tower's south face is inside the 5 m margin; 6 m is not.
    with pytest.raises(RouteError, match="goal .* is blocked"):
        plan_route(heights, (0.0, 0.0, 20.0), (47.0, 60.0), altitude_m=20.0)
    _assert_flyable(heights, plan_route(heights, (0.0, 0.0, 20.0), (44.0, 60.0), altitude_m=20.0),
                    (0.0, 0.0, 20.0), (44.0, 60.0))
    # Above the tower and its vertical margin the same goal is fine.
    route = plan_route(heights, (0.0, 0.0, 50.0), (60.0, 60.0), altitude_m=50.0)
    _assert_flyable(heights, route, (0.0, 0.0, 50.0), (60.0, 60.0))
    with pytest.raises(RouteError, match=r"goal \(60\.0, 60\.0\) is blocked on every layer up to 40\.0 m"):
        plan_route(heights, (0.0, 0.0, 20.0), (60.0, 60.0), mode="climb", max_altitude_m=40.0)


def test_unknown_cells_are_never_crossed(tmp_path):
    # Tile (0, 0), north and east 0..250, was not surveyed (unloaded in game).
    heights = _heights(tmp_path, lambda n, e: 0.0, [t for t in TILES if t != (0, 0)])
    start, goal = (-50.0, 125.0, 20.0), (300.0, 125.0)

    with pytest.raises(RouteError, match="does not know"):
        verify_route(heights, [start, (*goal, 20.0)], 5.0, 5.0)
    route = plan_route(heights, start, goal, altitude_m=20.0)
    _assert_flyable(heights, route, start, goal)
    assert any(e < -5.0 or e > 255.0 for _, e, _ in route.waypoints)

    with pytest.raises(RouteError, match=r"goal \(600\.0, 0\.0\) is outside the surveyed area"):
        plan_route(heights, start, (600.0, 0.0), altitude_m=20.0)
    with pytest.raises(RouteError, match=r"goal \(100\.0, 100\.0\) is outside the surveyed area"):
        plan_route(heights, start, (100.0, 100.0), altitude_m=20.0)
    with pytest.raises(RouteError, match=r"start \(248\.0, 125\.0\) is outside the surveyed area"):
        plan_route(heights, (248.0, 125.0, 20.0), goal, altitude_m=20.0)


def test_climb_mode_goes_over_a_low_block_climbing_before_it_and_descending_after_it(tmp_path):
    # A 300 m long block, 25 m high: over it is far shorter than around it.
    heights = _heights(tmp_path, _box(-150, 150, 100, 150, 25.0))
    start, goal = (0.0, 0.0, 20.0), (0.0, 300.0)

    route = plan_route(heights, start, goal, mode="climb")

    _assert_flyable(heights, route, start, goal)
    ups = [u for _, _, u in route.waypoints]
    # The lowest layer clearing 25 m by 5 m, 5 m layers up from the vehicle's 20 m; back at 20 m at the goal.
    assert max(ups) == 30.0 and ups[0] == 20.0 and ups[-1] == 20.0
    assert all(abs(n) < 150.0 for n, _, _ in route.waypoints)  # over, not around
    legs = list(zip(route.waypoints, route.waypoints[1:]))
    climbs = [a for a, b in legs if b[2] > a[2]]
    descents = [a for a, b in legs if b[2] < a[2]]
    assert climbs and descents
    assert all(e <= 100.0 - 5.0 for _, e, _ in climbs)  # climbed before entering the block's margin
    assert all(e >= 150.0 + 5.0 for _, e, _ in descents)  # descended only after leaving it


def test_climb_mode_goes_around_a_tall_tower_and_over_it_only_when_there_is_no_way_around(tmp_path):
    start, goal = (0.0, 0.0, 20.0), (0.0, 300.0)
    tower = _heights(tmp_path / "tower", _box(-10, 10, 140, 160, 120.0))
    route = plan_route(tower, start, goal, mode="climb")
    _assert_flyable(tower, route, start, goal)
    assert all(u == 20.0 for _, _, u in route.waypoints)
    assert any(abs(n) >= 15.0 for n, _, _ in route.waypoints)

    # The same height across the whole surveyed area: over it is the only way.
    wall = _heights(tmp_path / "wall", _box(-250, 500, 140, 160, 120.0))
    route = plan_route(wall, start, goal, mode="climb")
    _assert_flyable(wall, route, start, goal)
    assert max(u for _, _, u in route.waypoints) == 125.0
    with pytest.raises(RouteError, match="no route within the search box .* layers 20.0-120.0 m"):
        plan_route(wall, start, goal, mode="climb", max_altitude_m=120.0)


def test_verify_route_refuses_a_leg_through_an_obstacle_and_the_planner_checks_its_arguments(tmp_path):
    heights = _heights(tmp_path, _box(-150, 150, 100, 150, 25.0))

    with pytest.raises(RouteError, match=r"leg 2 \(0\.0, 0\.0, 30\.0\) -> \(0\.0, 300\.0, 20\.0\) clears .* less than 5 m"):
        verify_route(heights, [(0.0, 0.0, 20.0), (0.0, 0.0, 30.0), (0.0, 300.0, 20.0)], 5.0, 5.0)
    with pytest.raises(RouteError, match="leg 1"):
        verify_route(heights, [(0.0, 120.0, 25.0)], 5.0, 5.0)

    start, goal = (0.0, 0.0, 20.0), (0.0, 300.0)
    for kwargs, reason in (
        ({}, "fixed mode needs altitude_m"),
        ({"mode": "spiral"}, "mode must be 'fixed' or 'climb'"),
        ({"altitude_m": 20.0, "horizontal_margin_m": 60.0}, "horizontal_margin_m must be within 0-50 m"),
        ({"altitude_m": 20.0, "vertical_margin_m": -1.0}, "vertical_margin_m must be within 0-50 m"),
        ({"altitude_m": math.nan}, "must be finite"),
        ({"mode": "climb", "max_altitude_m": 10.0}, "max_altitude_m 10 is below the lowest altitude 20.0 m"),
    ):
        with pytest.raises(RouteError, match=reason):
            plan_route(heights, start, goal, **kwargs)
