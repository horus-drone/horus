"""GTA V map coordinates, landmark gazetteer, and 5 m height-map terrain queries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from horus.bench.catalog import SURVEY_ORIGIN, load_spots
from horus.maps.heights import NO_HIT, UNSURVEYED, HeightMap


@dataclass(frozen=True, slots=True)
class GtaLocation:
    """A known place on the GTA V map (coordinates aligned to the 5 m survey grid)."""

    id: str
    name: str
    x: float
    y: float
    radius_m: float
    tags: tuple[str, ...]
    description: str
    spot: str | None = None


def snap_to_survey_grid(x: float, y: float) -> tuple[float, float]:
    """Snap a GTA (x, y) origin to the 5 m height-survey grid anchored at SURVEY_ORIGIN."""
    sx = SURVEY_ORIGIN[0] + round((x - SURVEY_ORIGIN[0]) / 5.0) * 5.0
    sy = SURVEY_ORIGIN[1] + round((y - SURVEY_ORIGIN[1]) / 5.0) * 5.0
    return float(sx), float(sy)


def gta_to_survey_ne(x: float, y: float) -> tuple[float, float]:
    """Convert GTA world (x, y) into (north_m, east_m) relative to SURVEY_ORIGIN (heading 0)."""
    return (y - SURVEY_ORIGIN[1], x - SURVEY_ORIGIN[0])


def local_ne_to_gta(
    north_m: float,
    east_m: float,
    origin_x: float,
    origin_y: float,
    heading_deg: float = 0.0,
) -> tuple[float, float]:
    """Inverse of horus.maps.gta.game_to_ned (matches PoseMapping.NedToGta)."""
    h = math.radians(heading_deg)
    x = origin_x - north_m * math.sin(h) + east_m * math.cos(h)
    y = origin_y + north_m * math.cos(h) + east_m * math.sin(h)
    return x, y


# Broad gazetteer across Los Santos and Blaine County so the mission builder can pick places
# anywhere on the GTA V map (beyond the 14 hand-picked bench/gta_spots.yaml entries).
GTA_GAZETTEER: tuple[GtaLocation, ...] = (
    GtaLocation(
        "legion_square",
        "Legion Square",
        195.0,
        -933.0,
        100.0,
        ("city", "urban", "downtown", "plaza", "park", "square"),
        "Downtown Los Santos plaza with open walkways, planters and surrounding towers",
        spot="legion_square",
    ),
    GtaLocation(
        "grove_gas_station",
        "Davis Gas Station",
        -70.0,
        -1763.0,
        90.0,
        ("gas_station", "city", "urban", "station", "fuel", "parking", "road"),
        "LTD Gasoline station and forecourt in Davis, south Los Santos",
    ),
    GtaLocation(
        "mirror_park_gas",
        "Mirror Park Gas Station",
        1180.0,
        -328.0,
        90.0,
        ("gas_station", "suburb", "station", "fuel", "parking"),
        "LTD Gasoline station along Mirror Park Boulevard",
    ),
    GtaLocation(
        "sandy_shores_gas",
        "Route 68 Gas Station",
        1690.0,
        3587.0,
        100.0,
        ("gas_station", "desert", "rural", "station", "fuel", "countryside"),
        "Desert gas station and roadside lot in Sandy Shores",
    ),
    GtaLocation(
        "mirror_park",
        "Mirror Park",
        1085.0,
        -653.0,
        100.0,
        ("park", "lake", "suburb", "city", "trees"),
        "Suburban lake park in east Los Santos",
        spot="mirror_park",
    ),
    GtaLocation(
        "sandy_shores",
        "Sandy Shores",
        1765.0,
        3592.0,
        110.0,
        ("desert", "town", "rural", "countryside", "open"),
        "Desert town south of the Alamo Sea",
        spot="sandy_shores",
    ),
    GtaLocation(
        "vespucci_beach",
        "Vespucci Beach",
        -1185.0,
        -1513.0,
        100.0,
        ("beach", "coast", "promenade", "ocean", "city"),
        "Vespucci Beach boardwalk and sandy shore",
        spot="vespucci_beach",
    ),
    GtaLocation(
        "port_of_ls",
        "Port of Los Santos",
        805.0,
        -2988.0,
        120.0,
        ("docks", "port", "industrial", "containers", "harbor", "warehouse"),
        "Industrial shipping docks and container yards",
        spot="port_of_ls",
    ),
    GtaLocation(
        "richman",
        "Richman Hills",
        -1370.0,
        92.0,
        100.0,
        ("hills", "suburb", "residential", "trees", "mansions"),
        "Tree-lined hillside neighbourhood in west Los Santos",
        spot="richman",
    ),
    GtaLocation(
        "del_perro_pier",
        "Del Perro Pier",
        -1605.0,
        -1033.0,
        90.0,
        ("pier", "beach", "coast", "boardwalk"),
        "Del Perro Pier entrance and beachfront lot",
        spot="del_perro_pier",
    ),
    GtaLocation(
        "mount_chiliad_base",
        "Mount Chiliad Base",
        -775.0,
        5597.0,
        110.0,
        ("mountain", "forest", "wilderness", "trail", "rural", "trees"),
        "Forest foothills and trailhead at the base of Mount Chiliad",
        spot="mount_chiliad_base",
    ),
    GtaLocation(
        "alamo_sea_shore",
        "Alamo Sea Shore",
        1305.0,
        4262.0,
        110.0,
        ("desert", "lake", "shore", "rural", "countryside"),
        "North shore of the Alamo Sea",
        spot="alamo_sea_shore",
    ),
    GtaLocation(
        "vinewood_hills",
        "Vinewood Hills",
        -395.0,
        1222.0,
        100.0,
        ("hills", "forest", "trees", "scrub", "wilderness"),
        "Vinewood Hills scrubland and winding hill roads",
        spot="vinewood_hills",
    ),
    GtaLocation(
        "paleto_bay",
        "Paleto Bay",
        -125.0,
        6422.0,
        110.0,
        ("town", "coastal", "rural", "north", "suburb"),
        "Small coastal town in northern Blaine County",
        spot="paleto_bay",
    ),
    GtaLocation(
        "grapeseed",
        "Grapeseed Farmland",
        1685.0,
        4882.0,
        120.0,
        ("farm", "rural", "countryside", "field", "open"),
        "Agricultural fields and barns in Grapeseed",
        spot="grapeseed",
    ),
    GtaLocation(
        "el_ysian_island",
        "Elysian Island",
        170.0,
        -3058.0,
        110.0,
        ("industrial", "docks", "warehouse", "harbor"),
        "Industrial docks and storage yards on Elysian Island",
        spot="el_ysian_island",
    ),
    GtaLocation(
        "observatory",
        "Galileo Observatory",
        -440.0,
        1077.0,
        100.0,
        ("hills", "landmark", "plaza", "overlook"),
        "Galileo Observatory plaza overlooking Los Santos",
        spot="observatory",
    ),
    GtaLocation(
        "lsia_apron",
        "Los Santos International Airport",
        -1135.0,
        -2913.0,
        130.0,
        ("airport", "runway", "open", "tarmac", "industrial"),
        "Open tarmac and hangar aprons at LSIA",
    ),
    GtaLocation(
        "cypress_flats",
        "Cypress Flats Industrial",
        815.0,
        -2118.0,
        100.0,
        ("industrial", "warehouse", "city", "alley", "urban"),
        "Dense industrial blocks and alleys in Cypress Flats",
    ),
    GtaLocation(
        "la_mesa_yards",
        "La Mesa Yards",
        835.0,
        -1098.0,
        100.0,
        ("city", "urban", "industrial", "parking", "warehouse"),
        "Urban yards, bridges and freight lots in La Mesa",
    ),
    GtaLocation(
        "paleto_forest",
        "Paleto Forest",
        -590.0,
        5322.0,
        110.0,
        ("forest", "trees", "wilderness", "woods", "rural"),
        "Dense timber forest near the Paleto Bay sawmill",
    ),
    GtaLocation(
        "vinewood_bowl",
        "Vinewood Bowl",
        685.0,
        567.0,
        100.0,
        ("park", "amphitheatre", "hills", "city"),
        "Open-air amphitheatre and parking lot in the Vinewood hills",
    ),
    GtaLocation(
        "highway_rest_stop",
        "Great Ocean Highway Rest Stop",
        -2550.0,
        2322.0,
        100.0,
        ("highway", "road", "gas_station", "coast", "rural"),
        "Roadside gas station and parking lot along Great Ocean Highway",
    ),
)


def all_known_locations() -> dict[str, GtaLocation]:
    """Return all gazetteer entries merged with bench/gta_spots.yaml."""
    locations = {loc.id: loc for loc in GTA_GAZETTEER}
    for spot_id, spot in load_spots().items():
        if spot_id not in locations:
            locations[spot_id] = GtaLocation(
                id=spot_id,
                name=spot_id.replace("_", " ").title(),
                x=spot.x,
                y=spot.y,
                radius_m=spot.radius_m,
                tags=(spot.split,),
                description=spot.description,
                spot=spot_id,
            )
    return locations


@dataclass(frozen=True, slots=True)
class CellClassification:
    """Surface status of one GTA world point queried from the 5 m height map."""

    status: str  # "solid" | "water" | "unsurveyed" | "wall" | "unknown"
    ground_up_m: float | None
    max_neighbor_step_m: float | None = None


class TerrainOracle:
    """Terrain, water, wall, reachability, and line-of-sight queries over GTA V.

    Uses the 5 m GTA height survey (`horus.maps.heights.HeightMap`) when available, and falls back
    gracefully to map-bounds checks when local height tiles are absent.
    """

    WALL_STEP_M = 3.5

    def __init__(self, heightmap: HeightMap | None = None) -> None:
        self.heightmap = heightmap

    @classmethod
    def from_dir(cls, heights_dir: str | Path | None) -> TerrainOracle:
        if heights_dir is None:
            return cls(None)
        path = Path(heights_dir)
        if not (path / "index.json").is_file():
            return cls(None)
        return cls(HeightMap(path))

    @property
    def source(self) -> str:
        return "heightmap" if self.heightmap is not None else "bounds_only"

    def _raw_cell_value(self, survey_n: float, survey_e: float) -> int | None:
        hm = self.heightmap
        if hm is None:
            return None
        row = math.floor(survey_n / hm.cell_m)
        col = math.floor(survey_e / hm.cell_m)
        n = hm.cells_per_side
        tx, i = divmod(col, n)
        ty, j = divmod(row, n)
        if (tx, ty) not in hm._tiles:
            return None
        heights = hm._tile(tx, ty)
        if heights is None:
            return None
        return int(heights[j * n + i])

    def _world_to_hm_ne(self, gta_x: float, gta_y: float) -> tuple[float, float]:
        hm = self.heightmap
        if hm is None:
            return gta_to_survey_ne(gta_x, gta_y)
        origin = hm.index["origin"]
        ox = float(origin["x"])
        oy = float(origin["y"])
        h = math.radians(float(origin.get("heading_deg", 0.0)))
        dx, dy = gta_x - ox, gta_y - oy
        return (dy * math.cos(h) - dx * math.sin(h), dx * math.cos(h) + dy * math.sin(h))

    def classify_gta_xy(self, gta_x: float, gta_y: float) -> CellClassification:
        if self.heightmap is None:
            return CellClassification("unknown", None, None)
        sn, se = self._world_to_hm_ne(gta_x, gta_y)
        raw = self._raw_cell_value(sn, se)
        if raw is None or raw == UNSURVEYED:
            return CellClassification("unsurveyed", None, None)
        if raw == NO_HIT:
            return CellClassification("water", self.heightmap.top_up_m(sn, se), None)
        up = self.heightmap.top_up_m(sn, se)
        if up is None:
            return CellClassification("unsurveyed", None, None)
        # Check the 4-neighborhood height jump: steep edges indicate building facades / cliffs.
        c = self.heightmap.cell_m
        max_step = 0.0
        for dn, de in ((c, 0.0), (-c, 0.0), (0.0, c), (0.0, -c)):
            nb_raw = self._raw_cell_value(sn + dn, se + de)
            if nb_raw is None or nb_raw in (NO_HIT, UNSURVEYED):
                continue
            nb_up = self.heightmap.top_up_m(sn + dn, se + de)
            if nb_up is not None:
                max_step = max(max_step, abs(nb_up - up))
        if max_step >= self.WALL_STEP_M:
            return CellClassification("wall", up, max_step)
        return CellClassification("solid", up, max_step)

    def classify_local(
        self,
        north_m: float,
        east_m: float,
        origin_x: float,
        origin_y: float,
        heading_deg: float = 0.0,
    ) -> CellClassification:
        gx, gy = local_ne_to_gta(north_m, east_m, origin_x, origin_y, heading_deg)
        return self.classify_gta_xy(gx, gy)

    def is_placeable(
        self,
        north_m: float,
        east_m: float,
        origin_x: float,
        origin_y: float,
        heading_deg: float = 0.0,
    ) -> tuple[bool, CellClassification]:
        cls = self.classify_local(north_m, east_m, origin_x, origin_y, heading_deg)
        if cls.status in ("solid", "unknown"):
            return True, cls
        return False, cls

    def check_aerial_reachability(
        self,
        target_n: float,
        target_e: float,
        origin_x: float,
        origin_y: float,
        heading_deg: float = 0.0,
        *,
        max_cruise_agl_m: float = 120.0,
        clearance_m: float = 5.0,
    ) -> tuple[bool, str]:
        """Verify an aerial corridor exists from home (0, 0) to above the target."""
        if self.heightmap is None:
            return True, "heightmap unavailable (bounds-only check)"
        home_sn, home_se = self._world_to_hm_ne(origin_x, origin_y)
        tx, ty = local_ne_to_gta(target_n, target_e, origin_x, origin_y, heading_deg)
        tgt_sn, tgt_se = self._world_to_hm_ne(tx, ty)
        home_up = self.heightmap.top_up_m(home_sn, home_se)
        if home_up is None:
            return False, "home origin cell is unsurveyed"
        peak = self.heightmap.max_along_segment((home_sn, home_se), (tgt_sn, tgt_se), radius_m=2.0)
        if peak is None:
            return False, "corridor from home to objective crosses unsurveyed tiles"
        required_up = peak + clearance_m
        if required_up - home_up > max_cruise_agl_m:
            return False, f"corridor requires {required_up - home_up:.1f} m above home (limit {max_cruise_agl_m:g} m)"
        return True, f"reachable at {required_up - home_up:.1f} m above home"

    def check_line_of_sight(
        self,
        target_n: float,
        target_e: float,
        origin_x: float,
        origin_y: float,
        heading_deg: float = 0.0,
        *,
        vantage_distances_m: Iterable[float] = (12.0, 22.0, 32.0),
        vantage_altitudes_m: Iterable[float] = (6.0, 14.0, 24.0),
    ) -> tuple[bool, str]:
        """Verify at least one reachable drone vantage point has unobstructed line of sight."""
        if self.heightmap is None:
            return True, "heightmap unavailable (bounds-only check)"
        tx, ty = local_ne_to_gta(target_n, target_e, origin_x, origin_y, heading_deg)
        tgt_sn, tgt_se = self._world_to_hm_ne(tx, ty)
        tgt_up = self.heightmap.top_up_m(tgt_sn, tgt_se)
        if tgt_up is None:
            return False, "objective cell is unsurveyed"
        target_z = tgt_up + 1.0  # Actor center height above ground.
        for dist_m in vantage_distances_m:
            for angle_deg in range(0, 360, 45):
                rad = math.radians(angle_deg)
                vn = target_n + dist_m * math.cos(rad)
                ve = target_e + dist_m * math.sin(rad)
                vx, vy = local_ne_to_gta(vn, ve, origin_x, origin_y, heading_deg)
                v_sn, v_se = self._world_to_hm_ne(vx, vy)
                v_ground = self.heightmap.top_up_m(v_sn, v_se)
                if v_ground is None:
                    continue
                for agl in vantage_altitudes_m:
                    v_z = max(v_ground, tgt_up) + agl
                    if self._ray_clear(v_sn, v_se, v_z, tgt_sn, tgt_se, target_z):
                        return True, f"clear line of sight from {dist_m:g} m away at +{agl:g} m"
        return False, "no unobstructed vantage point found around objective"

    def _ray_clear(
        self,
        a_n: float,
        a_e: float,
        a_z: float,
        b_n: float,
        b_e: float,
        b_z: float,
    ) -> bool:
        assert self.heightmap is not None
        length = math.hypot(b_n - a_n, b_e - a_e)
        steps = max(4, int(math.ceil(length / max(self.heightmap.cell_m * 0.5, 1.0))))
        for i in range(1, steps):
            t = i / steps
            sn = a_n + (b_n - a_n) * t
            se = a_e + (b_e - a_e) * t
            sz = a_z + (b_z - a_z) * t
            surface = self.heightmap.top_up_m(sn, se)
            if surface is None or surface > sz - 0.5:
                return False
        return True
