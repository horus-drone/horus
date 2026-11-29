"""Build a place extract and a 5 m height survey from a generated Gazebo layout."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from horus.geo import latlon_from_ned
from horus.maps.heights import HEADER, MAGIC, SURVEY_FORMAT, TILE_M, TILE_VERSION, build_height_directory
from sim.worldgen.geometry import Primitive, parse_scenery_sidecar, scenery_sidecar_path
from sim.worldgen.sdf import LATITUDE, LONGITUDE
from sim.worldgen.surface import TriangulatedGrid

SITL_ORIGIN = (LATITUDE, LONGITUDE)
CELL_M = 5.0
_N = int(TILE_M / CELL_M)
_TILE_HEIGHTS = struct.Struct(f"<{_N * _N}h")
Point = tuple[float, float]


@dataclass(frozen=True)
class NamedArea:
    name: str
    kind: str
    center: Point
    polygon: tuple[Point, ...]


@dataclass(frozen=True)
class Obstacle:
    """Conservative world-space bounds of a static collision proxy."""

    west: float
    south: float
    east: float
    north: float
    top_z: float


def named_areas(layout: dict) -> list[NamedArea]:
    areas, home = layout["areas"], tuple(layout["home"])
    result = []
    for key, kind in (("plaza", "square"), ("park", "park"), ("clearing", "clearing")):
        entries = areas.get(key + "s", [areas[key]] if key in areas else [])
        index = 0
        for entry in sorted(entries, key=lambda item: math.dist(home, item["center"])):
            x, y = center = tuple(entry["center"])
            if "half_size" in entry:
                r = entry["half_size"]
                polygon = ((x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r))
            else:
                r = entry["radius"]
                polygon = tuple((x + r * math.cos(angle), y + r * math.sin(angle))
                                for angle in (i * math.tau / 32 for i in range(32)))
            if center == home:
                name = f"Home {key.title()}"
            else:
                index += 1
                name = key.title() if index == 1 else f"{key.title()} {index}"
            result.append(NamedArea(name, kind, center, polygon))
    return result


def place_extract(layout: dict) -> dict:
    elements: list[dict] = []
    home_x, home_y = home = tuple(layout["home"])

    def add_node(point: Point, tags: dict | None = None) -> int:
        x, y = point
        lat, lon = latlon_from_ned(y - home_y, x - home_x, SITL_ORIGIN)
        id_ = len(elements) + 1
        elements.append({"type": "node", "id": id_, "lat": lat, "lon": lon,
                         **({"tags": tags} if tags else {})})
        return id_

    for area in named_areas(layout):
        nodes = [add_node(point) for point in area.polygon]
        elements.append({"type": "way", "id": len(elements) + 1, "nodes": nodes + nodes[:1],
                         "tags": {"name": area.name, "leisure": area.kind}})
    add_node(home, {"name": "Home", "amenity": "landing_pad"})
    areas = layout["areas"]
    camps = areas.get("camps", [areas["camp"]] if "camp" in areas else [])
    for index, camp in enumerate(sorted(camps, key=lambda camp: math.dist(home, camp)), 1):
        add_node(camp, {"name": "Camp" if index == 1 else f"Camp {index}", "amenity": "campsite"})
    if "bus_stop" in areas:
        add_node(areas["bus_stop"], {"name": "Bus Stop", "highway": "bus_stop"})
    return {"elements": elements}


def load_ground(layout_path: Path, layout: dict) -> TriangulatedGrid:
    if layout.get("ground") is None:
        return TriangulatedGrid(None)
    import numpy as np

    spec = layout["ground"]
    heights = np.load(layout_path.parent / spec["file"], allow_pickle=False)
    return TriangulatedGrid(heights, *spec["origin_xy"], spec["cell_m"])


def obstacle_bounds(primitive: Primitive) -> Obstacle:
    x, y, z, roll, pitch, yaw = primitive.transform
    if primitive.shape == "box":
        # Half extents of its ENU envelope: |Rz Ry Rx| multiplied by local half extents.
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        hx, hy, hz = (size / 2 for size in primitive.size)
        dx = abs(cy * cp) * hx + abs(cy * sp * sr - sy * cr) * hy + abs(cy * sp * cr + sy * sr) * hz
        dy = abs(sy * cp) * hx + abs(sy * sp * sr + cy * cr) * hy + abs(sy * sp * cr - cy * sr) * hz
        dz = abs(sp) * hx + abs(cp * sr) * hy + abs(cp * cr) * hz
    elif primitive.shape == "sphere":
        dx = dy = dz = primitive.size[0]
    elif primitive.shape == "cylinder":
        dx = dy = primitive.size[0]  # worldgen cylinders are upright
        dz = primitive.size[1] / 2
    else:
        raise ValueError(f"unsupported obstacle {primitive.name!r} shape {primitive.shape!r}")
    return Obstacle(x - dx, y - dy, x + dx, y + dy, z + dz)


def scenery_obstacles(layout_path: Path, layout: dict) -> list[Obstacle]:
    path = (layout_path.parent / layout["scenery_collision"] if "scenery_collision" in layout
            else scenery_sidecar_path(layout_path.parent / layout["sdf"]))
    return [obstacle_bounds(proxy) for proxy in parse_scenery_sidecar(path.read_text(encoding="utf-8"))]


def _ground_top(ground: TriangulatedGrid, x: float, y: float) -> float:
    if ground.heights is None:
        return 0.0
    right, top = x + CELL_M, y + CELL_M
    corners = ((x, y, 0), (right, y, 0), (right, top, 0), (x, top, 0))
    # A terrain triangle's maximum in this cell is either on the boundary or at a grid node inside.
    height = max(-ground.segment_clearance(a, corners[(i + 1) % 4]) for i, a in enumerate(corners))
    m = ground.cell_m
    for row in range(math.ceil((y - ground.origin_y) / m), math.floor((top - ground.origin_y) / m) + 1):
        for col in range(math.ceil((x - ground.origin_x) / m), math.floor((right - ground.origin_x) / m) + 1):
            height = max(height, float(ground.heights[row][col]))
    return height


def _write_survey(path: Path, layout: dict, ground: TriangulatedGrid, obstacles: list[Obstacle]) -> None:
    home_x, home_y = layout["home"]
    (west, east), (south, north) = (layout["bounds"][axis] for axis in ("x", "y"))
    # A present HSRV tile can't represent unknown cells (NO_HIT means water). Only write full
    # tiles so the route planner cannot mistake unsurveyed outskirts for surveyed flat ground.
    tx0, tx1 = math.ceil((west - home_x) / TILE_M), math.floor((east - home_x) / TILE_M)
    ty0, ty1 = math.ceil((south - home_y) / TILE_M), math.floor((north - home_y) / TILE_M)
    if not (tx0 <= 0 < tx1 and ty0 <= 0 < ty1):
        raise ValueError("layout bounds must contain a full 250 m tile starting at home")
    roof_cells: dict[tuple[int, int], float] = {}
    for obstacle in obstacles:
        for row in range(max(ty0 * _N, math.floor((obstacle.south - home_y) / CELL_M)),
                         min(ty1 * _N, math.ceil((obstacle.north - home_y) / CELL_M))):
            for col in range(max(tx0 * _N, math.floor((obstacle.west - home_x) / CELL_M)),
                             min(tx1 * _N, math.ceil((obstacle.east - home_x) / CELL_M))):
                key = (row, col)
                roof_cells[key] = max(roof_cells.get(key, -math.inf), obstacle.top_z)
    for ty in range(ty0, ty1):
        for tx in range(tx0, tx1):
            heights = []
            for row in range(ty * _N, (ty + 1) * _N):
                y = home_y + row * CELL_M
                for col in range(tx * _N, (tx + 1) * _N):
                    x = home_x + col * CELL_M
                    height = max(_ground_top(ground, x, y), roof_cells.get((row, col), -math.inf))
                    heights.append(round(height * 10))
            data = HEADER.pack(MAGIC, TILE_VERSION, _N, tx, ty, CELL_M, len(heights))
            (path / f"{tx}_{ty}.bin").write_bytes(data + _TILE_HEIGHTS.pack(*heights))
    # Quantize the home datum the same way as the tile; on a flat home cell top_up_m(0, 0) is zero.
    home_z = round(ground.height(home_x, home_y) * 10) / 10
    metadata = {"format": SURVEY_FORMAT, "version": 1, "cell_m": CELL_M, "tile_m": TILE_M,
                "cells_per_side": _N, "origin": {"x": home_x, "y": home_y, "heading_deg": 0.0},
                "home_ground_z": home_z, "rest_above_ground_m": 0.0,
                "box": [ty0 * TILE_M, tx0 * TILE_M, math.nextafter(ty1 * TILE_M, -math.inf),
                        math.nextafter(tx1 * TILE_M, -math.inf)]}
    (path / "survey.json").write_text(json.dumps(metadata), encoding="utf-8")


def build_maps(layout_path: Path, out: Path) -> None:
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    ground = load_ground(layout_path, layout)
    obstacles = scenery_obstacles(layout_path, layout)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="bench-survey-") as survey:
        _write_survey(Path(survey), layout, ground, obstacles)
        build_height_directory(survey, out / "heights")
    (out / "places.json").write_text(json.dumps(place_extract(layout), indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    build_maps(args.layout, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
