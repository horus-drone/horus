"""Tests for sim/scripts/bench_maps.py: height surveys, OSM place extracts and climb routing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from horus.maps.heights import HeightMap
from horus.maps.osm import osm_to_map
from horus.maps.route import RouteError, plan_route as plan_height_route, verify_route
from sim.scripts import bench_maps
from sim.worldgen.geometry import Primitive, scenery_sidecar_text


def _write_two_box_layout(directory: Path, *, ground_file: str | None = None) -> Path:
    """Create a synthetic two-box layout covering [-250, 250) m in ENU."""
    proxies = [
        # Wide barrier across north [45, 55), east [-100, 100), top at 12.0 m so climb mode goes over it.
        Primitive(
            name="scenery_collision/box_barrier",
            model="world/scenery_collision",
            shape="box",
            transform=(0.0, 50.0, 6.0, 0.0, 0.0, 0.0),
            size=(200.0, 10.0, 12.0),
            static=True,
        ),
        # Taller block at east [60, 80), north [120, 140), top at 22.0 m.
        Primitive(
            name="scenery_collision/box_tower",
            model="world/scenery_collision",
            shape="box",
            transform=(70.0, 130.0, 11.0, 0.0, 0.0, 0.0),
            size=(20.0, 20.0, 22.0),
            static=True,
        ),
    ]
    sidecar = directory / "synthetic.scenery.json"
    sidecar.write_text(scenery_sidecar_text(proxies), encoding="utf-8")

    ground = None
    if ground_file is not None:
        # 500 m x 500 m grid on 10 m cells (51 x 51), raised 1.5 m everywhere except home.
        grid = np.full((51, 51), 1.5, dtype=np.float32)
        grid[25, 25] = 0.0  # home (x=0, y=0)
        np.save(directory / ground_file, grid)
        ground = {"file": ground_file, "origin_xy": [-250.0, -250.0], "cell_m": 10.0}

    layout = {
        "world": "horus_synthetic_p50000",
        "kind": "urban",
        "seed": 50000,
        "canonical": False,
        "bounds": {"x": [-250, 250], "y": [-250, 250]},
        "home": [0.0, 0.0],
        "sdf": "synthetic.sdf",
        "scenery_collision": sidecar.name,
        "ground": ground,
        "areas": {
            "plazas": [{"center": [0.0, 0.0], "half_size": 10.0}],
            "parks": [
                {"center": [60.0, 40.0], "half_size": 12.0},
                {"center": [-90.0, 80.0], "half_size": 15.0},
            ],
            "bus_stop": [-30.0, 25.0],
            "clearings": [{"center": [-50.0, -40.0], "radius": 16.0}],
            "camps": [[80.0, -60.0]],
        },
    }
    layout_path = directory / "synthetic.layout.json"
    layout_path.write_text(json.dumps(layout), encoding="utf-8")
    return layout_path


def test_two_box_layout_builds_height_map_osm_places_and_climb_route(tmp_path: Path) -> None:
    layout_path = _write_two_box_layout(tmp_path)
    out = tmp_path / "maps"

    assert bench_maps.main([str(layout_path), "--out", str(out)]) == 0
    assert (out / "places.json").is_file()
    assert (out / "heights" / "index.json").is_file()

    # HeightMap reads 0 m at home, box heights +-0.1 m inside both boxes, and None outside survey.
    heights = HeightMap(out / "heights")
    assert heights.top_up_m(0.0, 0.0) == pytest.approx(0.0, abs=0.1)
    assert heights.top_up_m(12.5, 12.5) == pytest.approx(0.0, abs=0.1)
    for north_m in (47.5, 52.5):
        for east_m in (-37.5, -12.5, 2.5, 37.5):
            assert heights.top_up_m(north_m, east_m) == pytest.approx(12.0, abs=0.1)
    for north_m in (122.5, 137.5):
        for east_m in (62.5, 77.5):
            assert heights.top_up_m(north_m, east_m) == pytest.approx(22.0, abs=0.1)
    assert heights.top_up_m(520.0, 0.0) is None

    # osm_to_map accepts places.json and preserves named places and areas in local NED.
    extract = json.loads((out / "places.json").read_text(encoding="utf-8"))
    map_data = osm_to_map(extract, bench_maps.SITL_ORIGIN, {"source": "bench_maps"})
    place_by_name = {place.name: place for place in map_data.places}
    area_by_name = {area.name: area for area in map_data.areas}
    assert {"Home", "Bus Stop", "Camp"} <= place_by_name.keys()
    assert {"Home Plaza", "Park", "Park 2", "Clearing"} <= area_by_name.keys()
    assert place_by_name["Home"].north_m == pytest.approx(0.0, abs=0.2)
    assert place_by_name["Home"].east_m == pytest.approx(0.0, abs=0.2)
    # ENU (-30, 25) -> NED (north=25, east=-30)
    assert place_by_name["Bus Stop"].north_m == pytest.approx(25.0, abs=0.2)
    assert place_by_name["Bus Stop"].east_m == pytest.approx(-30.0, abs=0.2)

    # plan_height_route with climb mode climbs over the 12 m barrier and clears it with margin.
    route = plan_height_route(
        heights,
        start=(0.0, 0.0, 5.0),
        goal=(100.0, 0.0),
        mode="climb",
        altitude_m=5.0,
        max_altitude_m=40.0,
        horizontal_margin_m=5.0,
        vertical_margin_m=5.0,
    )
    assert route.waypoints[-1][:2] == pytest.approx((100.0, 0.0), abs=0.1)
    assert max(wp[2] for wp in route.waypoints) >= 17.0
    assert route.smallest_clearance_m >= 5.0
    assert verify_route(heights, route.waypoints, 5.0, 5.0) >= 5.0

    # A goal outside the surveyed area is refused rather than routed over unknown cells.
    with pytest.raises(RouteError, match="outside the surveyed area"):
        plan_height_route(
            heights,
            start=(0.0, 0.0, 10.0),
            goal=(550.0, 0.0),
            mode="climb",
            altitude_m=10.0,
        )


def test_terrain_ground_and_obstacles_combine_in_height_map(tmp_path: Path) -> None:
    layout_path = _write_two_box_layout(tmp_path, ground_file="ground.npy")
    out = tmp_path / "maps"
    bench_maps.build_maps(layout_path, out)

    heights = HeightMap(out / "heights")
    assert heights.top_up_m(15.0, 15.0) == pytest.approx(1.5, abs=0.1)
    assert heights.top_up_m(47.5, 2.5) == pytest.approx(12.0, abs=0.1)
    assert heights.top_up_m(127.5, 67.5) == pytest.approx(22.0, abs=0.1)
