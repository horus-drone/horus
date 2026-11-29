"""The drone board's height map (map.heights_path) and its plan_route tool."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from horus.config import HorusConfig, MapSettings, load_config
from horus.events import EventBus
from horus.flight import Pose
from horus.maps.heights import HeightError
from horus.maps.model import MapData, Place
from horus.maps.tiles import write_tile_directory
from horus.mcp_server.context import ToolContext
from horus.mcp_server.server import create_mcp
from tests.fakes import FakeFlight, call_tool, write_height_map

ROOT = Path(__file__).resolve().parents[1]


class _Executor:
    def note_supervisor_contact(self):
        pass

    def get_state(self):
        return {"state": "idle"}


def _context(config: HorusConfig) -> ToolContext:
    return ToolContext(None, config, _Executor(), FakeFlight(), None, perception_unavailable_reason=None,
                       event_log=None, image_publisher=None, event_bus=EventBus())


def _gta(tmp_path: Path, heights_path: Path) -> HorusConfig:
    """The shipped GTA profile with its map directories in ``tmp_path``."""
    tiles = tmp_path / "tiles"
    tiles.parent.mkdir(parents=True, exist_ok=True)
    write_tile_directory(MapData(places=(Place("Legion Square", "square", 0.0, 0.0),)), tiles, "gta")
    config = load_config(ROOT / "config" / "horus_gta.yaml")
    return replace(config, map=replace(config.map, data_path=str(tiles), heights_path=str(heights_path)))


def test_the_gta_drone_board_loads_its_height_map_and_a_gazebo_one_has_none(tmp_path):
    heights = write_height_map(tmp_path / "heights", lambda n, e: 0.0, [(0, 0)])
    version = json.loads((heights / "index.json").read_text(encoding="utf-8"))["version"]

    gta = _context(_gta(tmp_path, heights))
    assert gta.maps is not None and gta.heights is not None
    assert gta.heights.version == version and gta.heights_unavailable_reason is None

    gazebo = _context(load_config(ROOT / "config" / "horus.yaml"))
    assert gazebo.heights is None
    assert gazebo.heights_unavailable_reason == "no height map for this world (map.heights_path is not set)"


def test_the_gta_drone_board_starts_without_a_built_height_map_and_says_why(tmp_path):
    missing = tmp_path / "not-surveyed"
    ctx = _context(_gta(tmp_path, missing))
    assert ctx.maps is not None and ctx.heights is None
    assert ctx.heights_unavailable_reason.startswith(f"no height map for this world: {missing} has no index.json")

    mcp = create_mcp(_gta(tmp_path / "board", missing), _Executor(), FakeFlight(Pose(0.0, 0.0, 20.0)), None)
    answer = json.loads(call_tool(mcp, "plan_route", {"north_m": 100.0, "east_m": 0.0, "altitude_m": 20.0}))
    assert list(answer) == ["reason"] and answer["reason"].startswith("no height map for this world")

    # A directory that is there but is not a height map is a broken install: the server stops.
    missing.mkdir()
    (missing / "index.json").write_text('{"format": "something-else"}', encoding="utf-8")
    with pytest.raises(HeightError, match="is not a horus-gta-heights index"):
        _context(_gta(tmp_path / "broken", missing))


def test_plan_route_returns_verified_waypoints_from_the_vehicle(tmp_path):
    # A 30 m wall at east 100..105 from north -100 to 200 between the vehicle and the goal.
    heights = write_height_map(
        tmp_path / "heights", lambda n, e: 30.0 if 100 <= e < 105 and -100 <= n < 200 else 0.0,
        [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    version = json.loads((heights / "index.json").read_text(encoding="utf-8"))["version"]
    flight = FakeFlight(Pose(10.0, 20.0, 12.0))
    mcp = create_mcp(HorusConfig(map=MapSettings(heights_path=str(heights))), _Executor(), flight, None)

    route = json.loads(call_tool(mcp, "plan_route", {"north_m": 10.0, "east_m": 220.0, "altitude_m": 20.0}))

    assert set(route) == {"mode", "waypoints", "length_m", "smallest_clearance_m", "horizontal_margin_m",
                          "vertical_margin_m", "height_map_version"}
    assert route["mode"] == "fixed" and route["height_map_version"] == version
    waypoints = route["waypoints"]
    # Climb in place first, then around the wall's end, at 20 m all the way.
    assert waypoints[0] == {"north_m": 10.0, "east_m": 20.0, "up_m": 20.0}
    assert waypoints[-1] == {"north_m": 10.0, "east_m": 220.0, "up_m": 20.0}
    assert all(w["up_m"] == 20.0 for w in waypoints) and len(waypoints) >= 3
    assert any(w["north_m"] < -100.0 or w["north_m"] > 200.0 for w in waypoints)
    assert route["smallest_clearance_m"] >= 5.0 and route["length_m"] > 300.0
    assert flight.commands == []  # it plans; nothing flies

    for arguments, reason in (
        ({"north_m": 10.0, "east_m": 220.0}, "fixed mode needs altitude_m"),
        ({"north_m": 50.0, "east_m": 102.0, "altitude_m": 20.0}, "goal (50.0, 102.0) is blocked at 20.0 m"),
        ({"north_m": 900.0, "east_m": 0.0, "altitude_m": 20.0}, "goal (900.0, 0.0) is outside the surveyed area"),
    ):
        answer = json.loads(call_tool(mcp, "plan_route", arguments))
        assert list(answer) == ["reason"] and answer["reason"].startswith(reason), answer

    flight.telemetry().pose = None
    answer = json.loads(call_tool(mcp, "plan_route", {"north_m": 10.0, "east_m": 220.0, "altitude_m": 20.0}))
    assert answer == {"reason": "the vehicle position is unknown (no local position from the autopilot yet)"}
