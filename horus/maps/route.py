"""Obstacle-free routes over the height map (``horus.maps.heights``) for the drone board's
``plan_route``.

A route is a list of waypoints ``(north_m, east_m, up_m)`` that the AI pilot flies one ``goto`` at
a time; nothing here moves the drone. The first waypoint is the vehicle's own position at the
route's first altitude (climb or descend there first); every other leg is a straight 3-D line.

The rule, in both modes and for every leg: every cell whose square comes within the horizontal
margin of the leg's ground track must be known and its top at least the vertical margin below the
leg's lower end. Unknown (unsurveyed or unloaded) cells are never flown over.

- ``fixed``: one altitude for the whole route; A* on the height map's grid (cell centres, eight
  neighbours) inside the start-goal box plus ``SEARCH_PAD_M``, then the path is cut to few waypoints
  by line of sight.
- ``climb``: A* over (cell, altitude layer), layers ``LAYER_M`` apart from the lowest altitude up
  to ``max_altitude_m``; climbing and descending cost extra (``CLIMB_COST``, ``DESCENT_COST``), so
  the route goes over a low building and around a tall one. Altitude changes happen in place, so a
  leg climbs before it enters higher cells and descends only after it has left them.

``verify_route`` checks the returned waypoints against the height map itself before any route is
returned. Standard library only (the drone board's map code takes no dependency).
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from horus.maps.heights import HeightMap, segment_box_distance

# The search box around the start and the goal (m).
SEARCH_PAD_M = 300.0
# Climb mode: altitude layers this far apart (m).
LAYER_M = 5.0
# Climb mode: what one metre up or down costs, in metres of horizontal flight.
CLIMB_COST = 2.0
DESCENT_COST = 1.0
# Margins plan_route accepts (m).
MAX_MARGIN_M = 50.0
# Waypoints are rounded to this many decimals (0.1 m) and checked as rounded.
_ROUND_DIGITS = 1
# The grid's own corridor test counts a cell this much farther out than the height map does, so a
# leg the search accepts always passes the height map's exact test.
_SLACK_M = 1e-6
_NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
_START, _GOAL = 0, 1

Point = tuple[float, float, float]


class RouteError(ValueError):
    """No route: the message is the reason ``plan_route`` returns."""


@dataclass(frozen=True)
class Route:
    waypoints: tuple[Point, ...]
    # From the vehicle's position through every waypoint, in 3-D.
    length_m: float
    # The smallest height of a leg's lower end over the highest top within the horizontal margin.
    smallest_clearance_m: float
    height_map_version: str


def plan_route(
    heights: HeightMap,
    start: Point,
    goal: tuple[float, float],
    *,
    mode: str = "fixed",
    altitude_m: float | None = None,
    max_altitude_m: float = 150.0,
    horizontal_margin_m: float = 5.0,
    vertical_margin_m: float = 5.0,
) -> Route:
    """A verified route from ``start`` (the vehicle: north, east, up) to ``goal`` (north, east).

    ``fixed`` flies at ``altitude_m`` (required). ``climb`` searches layers from ``altitude_m``
    (default: the vehicle's altitude) up to ``max_altitude_m`` and ends at the goal on the lowest
    layer that is clear there. ``RouteError`` with the reason when there is no route.
    """
    if mode not in ("fixed", "climb"):
        raise RouteError(f"mode must be 'fixed' or 'climb', not {mode!r}")
    values = (*start, *goal, horizontal_margin_m, vertical_margin_m, max_altitude_m,
              *(() if altitude_m is None else (altitude_m,)))
    if not all(math.isfinite(float(v)) for v in values):
        raise RouteError("positions, altitudes and margins must be finite numbers")
    for name, margin in (("horizontal_margin_m", horizontal_margin_m), ("vertical_margin_m", vertical_margin_m)):
        if not 0.0 <= margin <= MAX_MARGIN_M:
            raise RouteError(f"{name} must be within 0-{MAX_MARGIN_M:g} m, not {margin:g}")
    if mode == "fixed":
        if altitude_m is None:
            raise RouteError("fixed mode needs altitude_m, the altitude (up_m) of the whole route")
        layers = [float(altitude_m)]
    else:
        lowest = float(start[2] if altitude_m is None else altitude_m)
        if max_altitude_m < lowest:
            raise RouteError(f"max_altitude_m {max_altitude_m:g} is below the lowest altitude {lowest:.1f} m")
        layers = [lowest + k * LAYER_M for k in range(int((max_altitude_m - lowest) // LAYER_M) + 1)]

    search = _Search(heights, (float(start[0]), float(start[1])), (float(goal[0]), float(goal[1])),
                     layers, float(horizontal_margin_m), float(vertical_margin_m))
    start_layer = search.lowest_clear_layer(_START, "start")
    goal_layer = search.lowest_clear_layer(_GOAL, "goal")
    states = search.run(start_layer, goal_layer)
    waypoints = tuple((round(n, _ROUND_DIGITS), round(e, _ROUND_DIGITS), round(u, _ROUND_DIGITS))
                      for n, e, u in search.simplify(states))
    clearance = verify_route(heights, waypoints, horizontal_margin_m, vertical_margin_m)
    vehicle = (float(start[0]), float(start[1]), float(start[2]))
    length = sum(math.dist(a, b) for a, b in itertools.pairwise((vehicle, *waypoints)))
    return Route(waypoints, length, clearance, heights.version)


def verify_route(
    heights: HeightMap, waypoints: Sequence[Point], horizontal_margin_m: float, vertical_margin_m: float,
) -> float:
    """Check every leg between consecutive waypoints (a single waypoint: its own spot) along its whole
    ground track; returns the smallest clearance, ``RouteError`` for the first leg that fails."""
    if not waypoints:
        raise RouteError("a route needs at least one waypoint")
    legs = list(itertools.pairwise(waypoints)) or [(waypoints[0], waypoints[0])]
    smallest = math.inf
    for number, (a, b) in enumerate(legs, start=1):
        top = heights.max_along_segment((a[0], a[1]), (b[0], b[1]), horizontal_margin_m)
        if top is None:
            raise RouteError(f"leg {number} {_where(a)} -> {_where(b)} passes cells the height map does not know")
        clearance = min(a[2], b[2]) - top
        if clearance < vertical_margin_m - 1e-9:
            raise RouteError(
                f"leg {number} {_where(a)} -> {_where(b)} clears the highest top within "
                f"{horizontal_margin_m:g} m ({top:.1f} m up) by {clearance:.1f} m, less than {vertical_margin_m:g} m")
        smallest = min(smallest, clearance)
    return smallest


class _Search:
    """A* over (position, layer). Positions are the exact start (``_START``), the exact goal
    (``_GOAL``) and the cell centres of the search box (``2 + row * width + col``, box-relative)."""

    def __init__(self, heights: HeightMap, start: tuple[float, float], goal: tuple[float, float],
                 layers: list[float], margin: float, vertical_margin: float) -> None:
        self.heights = heights
        self.start, self.goal = start, goal
        self.layers = layers
        # The highest top a position or leg may have under it on each layer.
        self.ceilings = [altitude - vertical_margin for altitude in layers]
        self.margin = margin
        c = self.cell = heights.cell_m
        self.row0 = math.floor((min(start[0], goal[0]) - SEARCH_PAD_M) / c)
        self.col0 = math.floor((min(start[1], goal[1]) - SEARCH_PAD_M) / c)
        self.rows = math.floor((max(start[0], goal[0]) + SEARCH_PAD_M) / c) - self.row0 + 1
        self.cols = math.floor((max(start[1], goal[1]) + SEARCH_PAD_M) / c) - self.col0 + 1
        # Cells next to the exact start and goal (their own cell and its eight neighbours).
        self.start_cells = self._cells_around(start)
        self.goal_cells = self._cells_around(goal)
        reach = math.ceil(margin / c) + 1
        corner = (c / 2, c / 2)
        # Cell offsets each move's corridor covers, as the height map counts them.
        self.disc_offsets = _offsets(corner, corner, margin, reach, c)
        self.edge_offsets = {
            (dr, dc): _offsets(corner, (c / 2 + dr * c, c / 2 + dc * c), margin, reach, c) for dr, dc in _NEIGHBOURS
        }
        self._tops: dict[tuple[int, int], float] = {}
        self._disc: dict[int, float] = {}
        self._edge: dict[tuple[int, int], float] = {}
        self.unknown_cells = 0

    def lowest_clear_layer(self, position: int, name: str) -> int:
        top = self.disc_max(position)
        n, e = self.position(position)
        if math.isinf(top):
            raise RouteError(f"{name} ({n:.1f}, {e:.1f}) is outside the surveyed area: the height map does not "
                             f"know every cell within {self.margin:g} m of it")
        for layer, ceiling in enumerate(self.ceilings):
            if top <= ceiling:
                return layer
        highest = self.layers[-1]
        what = f"at {highest:.1f} m" if len(self.layers) == 1 else f"on every layer up to {highest:.1f} m"
        raise RouteError(f"{name} ({n:.1f}, {e:.1f}) is blocked {what}: the highest top within {self.margin:g} m "
                         f"is {top:.1f} m up, above {self.ceilings[-1]:.1f} m (the altitude less the "
                         f"{highest - self.ceilings[-1]:g} m vertical margin)")

    def run(self, start_layer: int, goal_layer: int) -> list[tuple[int, int]]:
        count = len(self.layers)
        goal_state = _GOAL * count + goal_layer
        first = _START * count + start_layer
        best = {first: 0.0}
        parent: dict[int, int] = {}
        queue = [(self._remaining(_START), 0.0, first)]
        while queue:
            _, cost, state = heapq.heappop(queue)
            if state == goal_state:
                path = [state]
                while path[-1] != first:
                    path.append(parent[path[-1]])
                return [divmod(s, count) for s in reversed(path)]
            if cost > best[state]:
                continue
            position, layer = divmod(state, count)
            for neighbour, step in self._moves(position, layer):
                total = cost + step
                if total < best.get(neighbour, math.inf):
                    best[neighbour] = total
                    parent[neighbour] = state
                    heapq.heappush(queue, (total + self._remaining(neighbour // count), total, neighbour))
        unknown = (f"; {self.unknown_cells} cells the search reached are not in the height map (unsurveyed or unloaded)"
                   if self.unknown_cells else "")
        raise RouteError(f"no route within the search box (the start-goal box plus {SEARCH_PAD_M:g} m) at "
                         f"{self._altitudes()} with {self.margin:g} m horizontal margin{unknown}")

    def simplify(self, states: list[tuple[int, int]]) -> list[Point]:
        """The path as few waypoints: runs on one layer cut by line of sight, joined by in-place
        climbs and descents."""
        runs: list[tuple[int, list[tuple[float, float]]]] = []
        for position, layer in states:
            point = self.position(position)
            if runs and runs[-1][0] == layer:
                runs[-1][1].append(point)
            else:
                runs.append((layer, [point]))
        waypoints: list[Point] = []
        for layer, points in runs:
            for n, e in self._line_of_sight(points, self.ceilings[layer]):
                # Several layers climbed or descended in one place are one vertical leg.
                if len(waypoints) >= 2 and waypoints[-1][:2] == waypoints[-2][:2] == (n, e):
                    waypoints.pop()
                waypoints.append((n, e, self.layers[layer]))
        return waypoints

    def _line_of_sight(self, points: list[tuple[float, float]], ceiling: float) -> list[tuple[float, float]]:
        kept = [points[0]]
        anchor = 0
        while anchor < len(points) - 1:
            if self._clear(points[anchor], points[-1], ceiling):
                kept.append(points[-1])
                break
            reach = anchor + 1
            while reach + 1 < len(points) - 1 and self._clear(points[anchor], points[reach + 1], ceiling):
                reach += 1
            kept.append(points[reach])
            anchor = reach
        return kept

    def _clear(self, a: tuple[float, float], b: tuple[float, float], ceiling: float) -> bool:
        top = self.heights.max_along_segment(a, b, self.margin)
        return top is not None and top <= ceiling

    def _moves(self, position: int, layer: int) -> Iterator[tuple[int, float]]:
        count = len(self.layers)
        ceiling = self.ceilings[layer]
        here = self.position(position)
        for neighbour in self._neighbours(position):
            if self.edge_max(position, neighbour) <= ceiling:
                yield neighbour * count + layer, math.dist(here, self.position(neighbour))
        if layer + 1 < count:
            yield position * count + layer + 1, CLIMB_COST * (self.layers[layer + 1] - self.layers[layer])
        if layer > 0 and self.disc_max(position) <= self.ceilings[layer - 1]:
            yield position * count + layer - 1, DESCENT_COST * (self.layers[layer] - self.layers[layer - 1])

    def _neighbours(self, position: int) -> Iterator[int]:
        if position == _GOAL:
            return
        if position == _START:
            yield _GOAL
            yield from self.start_cells
            return
        row, col = divmod(position - 2, self.cols)
        for dr, dc in _NEIGHBOURS:
            r, c = row + dr, col + dc
            if 0 <= r < self.rows and 0 <= c < self.cols:
                yield 2 + r * self.cols + c
        if position in self.goal_cells:
            yield _GOAL

    def position(self, position: int) -> tuple[float, float]:
        if position == _START:
            return self.start
        if position == _GOAL:
            return self.goal
        row, col = divmod(position - 2, self.cols)
        return ((self.row0 + row + 0.5) * self.cell, (self.col0 + col + 0.5) * self.cell)

    def disc_max(self, position: int) -> float:
        """Highest top within the margin of the position; ``inf`` when any of it is unknown."""
        top = self._disc.get(position)
        if top is None:
            if position in (_START, _GOAL):
                top = _known(self.heights.max_in_disc(*self.position(position), self.margin))
            else:
                row, col = self._global(position)
                top = max(self._top(row + i, col + j) for i, j in self.disc_offsets)
            self._disc[position] = top
        return top

    def edge_max(self, a: int, b: int) -> float:
        """Highest top within the margin of the straight move a-b; ``inf`` when any of it is unknown."""
        key = (a, b) if a < b else (b, a)
        top = self._edge.get(key)
        if top is None:
            if a in (_START, _GOAL) or b in (_START, _GOAL):
                top = _known(self.heights.max_along_segment(self.position(a), self.position(b), self.margin))
            else:
                (ra, ca), (rb, cb) = self._global(a), self._global(b)
                top = max(self._top(ra + i, ca + j) for i, j in self.edge_offsets[(rb - ra, cb - ca)])
            self._edge[key] = top
        return top

    def _top(self, row: int, col: int) -> float:
        top = self._tops.get((row, col))
        if top is None:
            known = self.heights.top_up_m((row + 0.5) * self.cell, (col + 0.5) * self.cell)
            if known is None:
                self.unknown_cells += 1
            top = self._tops[(row, col)] = _known(known)
        return top

    def _global(self, position: int) -> tuple[int, int]:
        row, col = divmod(position - 2, self.cols)
        return self.row0 + row, self.col0 + col

    def _cells_around(self, point: tuple[float, float]) -> frozenset[int]:
        row = math.floor(point[0] / self.cell) - self.row0
        col = math.floor(point[1] / self.cell) - self.col0
        return frozenset(2 + r * self.cols + c for r in range(row - 1, row + 2) for c in range(col - 1, col + 2)
                         if 0 <= r < self.rows and 0 <= c < self.cols)

    def _remaining(self, position: int) -> float:
        return math.dist(self.position(position), self.goal)

    def _altitudes(self) -> str:
        if len(self.layers) == 1:
            return f"{self.layers[0]:.1f} m"
        return f"layers {self.layers[0]:.1f}-{self.layers[-1]:.1f} m"


def _offsets(a: tuple[float, float], b: tuple[float, float], radius: float, reach: int, cell: float) -> tuple[tuple[int, int], ...]:
    """Offsets (rows, cols) from cell (0, 0) of every cell whose square comes within ``radius`` of
    segment a-b, given in metres from that cell's south-west corner."""
    return tuple(
        (i, j) for i in range(-reach - 1, reach + 2) for j in range(-reach - 1, reach + 2)
        if segment_box_distance(a, b, i * cell, j * cell, (i + 1) * cell, (j + 1) * cell) <= radius + _SLACK_M
    )


def _known(top: float | None) -> float:
    return math.inf if top is None else top


def _where(point: Point) -> str:
    return f"({point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f})"
