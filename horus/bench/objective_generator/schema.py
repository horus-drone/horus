"""Strict data model and YAML/JSON serialization for objective-generator missions."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from horus.bench.catalog import GtaAsset, load_catalog, load_spots

DIFFICULTIES = ("easy", "medium", "hard")
AMBIENT_MODES = ("controlled", "live")
MOTIONS = ("static", "idle", "route", "wander")
MOVING_MOTIONS = frozenset({"route", "wander"})
PROOF_MODES = ("camera", "map_spot", "either", "both")
TIMING_MODES = ("sighting", "track")
ACTOR_KINDS = ("ped", "vehicle", "prop")
MAX_GTA_ACTORS = 32
RESERVED_ACTOR_NAMES = frozenset({"horus_iris", "pitch_link", "ground"})

# Matches HorusGta ModConfig.WeatherTypes exactly.
WEATHER_TYPES = (
    "EXTRASUNNY",
    "CLEAR",
    "NEUTRAL",
    "SMOG",
    "FOGGY",
    "OVERCAST",
    "CLOUDS",
    "CLEARING",
    "RAIN",
    "THUNDER",
    "SNOW",
    "BLIZZARD",
    "SNOWLIGHT",
    "XMAS",
    "HALLOWEEN",
    "RAIN_HALLOWEEN",
    "SNOW_HALLOWEEN",
)
WEATHER_SET = frozenset(WEATHER_TYPES)

# GTA V playable map bounds (metres, world coordinates).
GTA_X_RANGE = (-4200.0, 4600.0)
GTA_Y_RANGE = (-4200.0, 8000.0)

_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9_]+$")


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        result: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError(f"mapping key {key!r} must be a string")
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


class _PlainDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def _id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or not _ID_RE.fullmatch(value):
        raise ValueError(f"{name} must match [A-Za-z0-9_-]+")
    return value


def _text(value: Any, name: str, choices: tuple[str, ...] = ()) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if choices and value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}")
    return value.strip()


def _num(value: Any, name: str, *, low: float | None = None, high: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if low is not None and out < low:
        raise ValueError(f"{name} must be >= {low}")
    if high is not None and out > high:
        raise ValueError(f"{name} must be <= {high}")
    return out


def _int(value: Any, name: str, *, low: int = 0, high: int | None = None) -> int:
    if type(value) is not int or value < low or (high is not None and value > high):
        bound = f"{low}..{high}" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be an integer in {bound}")
    return value


def _bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _pair(value: Any, name: str, *, low: float | None = None, high: float | None = None) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must have 2 numeric entries")
    a = _num(value[0], f"{name}[0]", low=low, high=high)
    b = _num(value[1], f"{name}[1]", low=low, high=high)
    return a, b


def _check_keys(raw: Any, name: str, *, allowed: set[str], required: tuple[str, ...] = ()) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be a mapping")
    for key in raw:
        if key not in allowed:
            raise ValueError(f"{name} has unknown key {key!r}")
    for key in required:
        if key not in raw:
            raise ValueError(f"{name} requires {key!r}")
    return raw


@dataclass(frozen=True, slots=True)
class PlaceSpec:
    """Mission origin anywhere on the GTA V map (named spot or arbitrary x, y)."""

    name: str
    description: str
    x: float
    y: float
    heading_deg: float = 0.0
    z: float | None = None
    radius_m: float = 100.0
    spot: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "x": self.x,
            "y": self.y,
            "heading_deg": self.heading_deg,
            "z": self.z,
            "radius_m": self.radius_m,
        }
        if self.spot is not None:
            out["spot"] = self.spot
        return out

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "place") -> PlaceSpec:
        data = _check_keys(
            raw,
            field_name,
            allowed={"name", "description", "x", "y", "heading_deg", "z", "radius_m", "spot"},
        )
        spot_name = data.get("spot")
        if spot_name is not None:
            spot_id = _id(spot_name, f"{field_name}.spot")
            spots = load_spots()
            if spot_id not in spots:
                raise ValueError(f"unknown GTA spot {spot_id!r}")
            sp = spots[spot_id]
            x = _num(data.get("x", sp.x), f"{field_name}.x", low=GTA_X_RANGE[0], high=GTA_X_RANGE[1])
            y = _num(data.get("y", sp.y), f"{field_name}.y", low=GTA_Y_RANGE[0], high=GTA_Y_RANGE[1])
            heading = _num(data.get("heading_deg", sp.heading_deg), f"{field_name}.heading_deg")
            z_raw = data.get("z", sp.z)
            z = None if z_raw is None else _num(z_raw, f"{field_name}.z", low=-100.0, high=1500.0)
            radius = _num(data.get("radius_m", sp.radius_m), f"{field_name}.radius_m", low=30.0, high=400.0)
            name = _text(data.get("name", spot_id.replace("_", " ").title()), f"{field_name}.name")
            desc = _text(data.get("description", sp.description), f"{field_name}.description")
            return cls(name=name, description=desc, x=x, y=y, heading_deg=heading, z=z, radius_m=radius, spot=spot_id)

        for req in ("x", "y"):
            if req not in data:
                raise ValueError(f"{field_name} requires {req!r} when 'spot' is not set")
        x = _num(data["x"], f"{field_name}.x", low=GTA_X_RANGE[0], high=GTA_X_RANGE[1])
        y = _num(data["y"], f"{field_name}.y", low=GTA_Y_RANGE[0], high=GTA_Y_RANGE[1])
        heading = _num(data.get("heading_deg", 0.0), f"{field_name}.heading_deg")
        z_raw = data.get("z")
        z = None if z_raw is None else _num(z_raw, f"{field_name}.z", low=-100.0, high=1500.0)
        radius = _num(data.get("radius_m", 100.0), f"{field_name}.radius_m", low=30.0, high=400.0)
        name = _text(data.get("name", f"GTA ({x:.0f}, {y:.0f})"), f"{field_name}.name")
        desc = _text(data.get("description", name), f"{field_name}.description")
        return cls(name=name, description=desc, x=x, y=y, heading_deg=heading, z=z, radius_m=radius, spot=None)


@dataclass(frozen=True, slots=True)
class EnvironmentSpec:
    """Weather, time of day, and ambient city density for a GTA mission."""

    weather: str | None = "CLEAR"
    hour: int | None = 12
    freeze_time: bool = True
    ambient: str = "controlled"

    def to_scene_dict(self) -> dict[str, Any]:
        return {
            "weather": self.weather,
            "hour": self.hour,
            "freeze_time": self.freeze_time,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "weather": self.weather,
            "hour": self.hour,
            "freeze_time": self.freeze_time,
            "ambient": self.ambient,
        }

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "environment") -> EnvironmentSpec:
        data = _check_keys(raw, field_name, allowed={"weather", "hour", "freeze_time", "ambient"})
        weather_raw = data.get("weather")
        if weather_raw is None:
            weather = None
        else:
            weather = _text(weather_raw, f"{field_name}.weather").upper()
            if weather not in WEATHER_SET:
                raise ValueError(f"{field_name}.weather must be one of {', '.join(WEATHER_TYPES)}")
        hour_raw = data.get("hour")
        hour = None if hour_raw is None else _int(hour_raw, f"{field_name}.hour", low=0, high=23)
        freeze = _bool(data.get("freeze_time", hour is not None), f"{field_name}.freeze_time")
        ambient = _text(data.get("ambient", "controlled"), f"{field_name}.ambient", AMBIENT_MODES)
        return cls(weather=weather, hour=hour, freeze_time=freeze, ambient=ambient)


@dataclass(frozen=True, slots=True)
class TimingSpec:
    """Mission timing rule: timed (fixed sim budget) or untimed (runs until drone says done)."""

    timed: bool = True
    budget_sim_s: float | None = 180.0

    def to_dict(self) -> dict[str, Any]:
        return {"timed": self.timed, "budget_sim_s": self.budget_sim_s}

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "timing") -> TimingSpec:
        data = _check_keys(raw, field_name, allowed={"timed", "budget_sim_s"})
        timed = _bool(data.get("timed", True), f"{field_name}.timed")
        budget_raw = data.get("budget_sim_s")
        if timed:
            if budget_raw is None:
                raise ValueError(f"{field_name}.budget_sim_s is required when timed is true")
            budget = _num(budget_raw, f"{field_name}.budget_sim_s", low=10.0)
            return cls(timed=True, budget_sim_s=budget)
        if budget_raw is not None:
            raise ValueError(f"{field_name}.budget_sim_s must be null when timed is false")
        return cls(timed=False, budget_sim_s=None)


@dataclass(frozen=True, slots=True)
class ActorSpec:
    """GTA entity specification, from bench/actors.yaml or a direct GTA model."""

    kind: str
    model: str
    catalog_id: str | None = None
    components: tuple[tuple[int, int, int], ...] | None = None
    color: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "model": self.model}
        if self.catalog_id is not None:
            out["catalog_id"] = self.catalog_id
        if self.components is not None:
            out["components"] = [list(row) for row in self.components]
        if self.color is not None:
            out["color"] = list(self.color)
        return out

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "actor") -> ActorSpec:
        if isinstance(raw, str):
            return cls.from_catalog(raw, field_name=field_name)
        data = _check_keys(
            raw,
            field_name,
            allowed={"catalog_id", "kind", "model", "components", "color"},
        )
        if "catalog_id" in data and data["catalog_id"] is not None:
            base = cls.from_catalog(data["catalog_id"], field_name=f"{field_name}.catalog_id")
            kind = _text(data.get("kind", base.kind), f"{field_name}.kind", ACTOR_KINDS)
            model = _text(data.get("model", base.model), f"{field_name}.model")
            if not _MODEL_RE.fullmatch(model):
                raise ValueError(f"{field_name}.model must be a GTA model name")
            components = base.components if "components" not in data else _parse_components(data["components"], kind, field_name)
            color = base.color if "color" not in data else _parse_color(data["color"], kind, field_name)
            return cls(kind=kind, model=model, catalog_id=base.catalog_id, components=components, color=color)

        for req in ("kind", "model"):
            if req not in data:
                raise ValueError(f"{field_name} requires {req!r} (or 'catalog_id')")
        kind = _text(data["kind"], f"{field_name}.kind", ACTOR_KINDS)
        model = _text(data["model"], f"{field_name}.model")
        if not _MODEL_RE.fullmatch(model):
            raise ValueError(f"{field_name}.model must be a GTA model name")
        components = _parse_components(data.get("components"), kind, field_name)
        color = _parse_color(data.get("color"), kind, field_name)
        return cls(kind=kind, model=model, catalog_id=None, components=components, color=color)

    @classmethod
    def from_catalog(cls, catalog_id: str, *, field_name: str = "actor") -> ActorSpec:
        cid = _id(catalog_id, field_name)
        catalog = load_catalog()
        entry = catalog.get(cid)
        if entry is None or entry.gta is None:
            raise ValueError(f"unknown GTA actor catalog id {cid!r}")
        asset: GtaAsset = entry.gta
        return cls(
            kind=asset.kind,
            model=asset.model,
            catalog_id=cid,
            components=asset.components,
            color=asset.color,
        )


def _parse_components(raw: Any, kind: str, field_name: str) -> tuple[tuple[int, int, int], ...] | None:
    if raw is None:
        return None
    if kind != "ped":
        raise ValueError(f"{field_name}.components is only allowed for peds")
    if not isinstance(raw, list) or len(raw) > 12:
        raise ValueError(f"{field_name}.components must be a list of at most 12 triplets")
    rows: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    for idx, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"{field_name}.components[{idx}] must have 3 integers")
        comp = _int(row[0], f"{field_name}.components[{idx}][0]", low=0, high=11)
        if comp in seen:
            raise ValueError(f"{field_name}.components has duplicate slot {comp}")
        seen.add(comp)
        rows.append((
            comp,
            _int(row[1], f"{field_name}.components[{idx}][1]", low=0),
            _int(row[2], f"{field_name}.components[{idx}][2]", low=0),
        ))
    return tuple(rows)


def _parse_color(raw: Any, kind: str, field_name: str) -> tuple[int, int] | None:
    if raw is None:
        return None
    if kind != "vehicle":
        raise ValueError(f"{field_name}.color is only allowed for vehicles")
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{field_name}.color must be a pair of 2 color indices")
    return (
        _int(raw[0], f"{field_name}.color[0]", low=0, high=159),
        _int(raw[1], f"{field_name}.color[1]", low=0, high=159),
    )


@dataclass(frozen=True, slots=True)
class SuccessRule:
    """Per-objective success rule defined before the run: proof, timing, and accuracy."""

    proof: str = "either"
    timing: str = "sighting"
    accuracy_m: float = 5.0
    duration_s: float | None = None
    min_iou: float = 0.25
    max_gap_s: float = 5.0
    min_coverage: float = 0.7
    max_range_m: float | None = None

    def plain_summary(self) -> str:
        proof_text = {
            "camera": "camera sighting (frame and box/track matching the true objective)",
            "map_spot": f"map coordinates within {self.accuracy_m:g} m of the true position",
            "either": f"either a camera sighting or map coordinates within {self.accuracy_m:g} m",
            "both": f"both a camera sighting and map coordinates within {self.accuracy_m:g} m",
        }[self.proof]
        if self.timing == "track":
            timing_text = (
                f"sustained tracking for at least {self.duration_s:g} s "
                f"(gaps <= {self.max_gap_s:g} s, coverage >= {int(round(self.min_coverage * 100))}%)"
            )
        else:
            timing_text = "checked at the moment of the sighting"
        extra = f"; camera range <= {self.max_range_m:g} m" if self.max_range_m is not None else ""
        return f"Proof: {proof_text}. Timing: {timing_text}. Accuracy: {self.accuracy_m:g} m{extra}."

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "proof": self.proof,
            "timing": self.timing,
            "accuracy_m": self.accuracy_m,
            "duration_s": self.duration_s,
            "min_iou": self.min_iou,
        }
        if self.timing == "track":
            out["max_gap_s"] = self.max_gap_s
            out["min_coverage"] = self.min_coverage
        if self.max_range_m is not None:
            out["max_range_m"] = self.max_range_m
        return out

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "success") -> SuccessRule:
        data = _check_keys(
            raw,
            field_name,
            allowed={"proof", "timing", "accuracy_m", "duration_s", "min_iou", "max_gap_s", "min_coverage", "max_range_m"},
        )
        proof = _text(data.get("proof", "either"), f"{field_name}.proof", PROOF_MODES)
        timing = _text(data.get("timing", "sighting"), f"{field_name}.timing", TIMING_MODES)
        accuracy_m = _num(data.get("accuracy_m", 5.0), f"{field_name}.accuracy_m", low=0.25, high=200.0)
        duration_raw = data.get("duration_s")
        if timing == "track":
            if duration_raw is None:
                raise ValueError(f"{field_name}.duration_s is required when timing is 'track'")
            duration_s = _num(duration_raw, f"{field_name}.duration_s", low=1.0, high=3600.0)
        else:
            duration_s = None if duration_raw is None else _num(duration_raw, f"{field_name}.duration_s", low=0.0, high=0.0)
            if duration_s == 0.0:
                duration_s = None
        min_iou = _num(data.get("min_iou", 0.25), f"{field_name}.min_iou", low=0.05, high=1.0)
        max_gap_s = _num(data.get("max_gap_s", 5.0), f"{field_name}.max_gap_s", low=0.5, high=60.0)
        min_coverage = _num(data.get("min_coverage", 0.7), f"{field_name}.min_coverage", low=0.1, high=1.0)
        max_range_raw = data.get("max_range_m")
        max_range_m = None if max_range_raw is None else _num(max_range_raw, f"{field_name}.max_range_m", low=1.0, high=300.0)
        return cls(
            proof=proof,
            timing=timing,
            accuracy_m=accuracy_m,
            duration_s=duration_s,
            min_iou=min_iou,
            max_gap_s=max_gap_s,
            min_coverage=min_coverage,
            max_range_m=max_range_m,
        )


@dataclass(frozen=True, slots=True)
class PlacementHint:
    """Optional anchor offset around origin; the seed shuffles within jitter_m."""

    north_m: float
    east_m: float
    jitter_m: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        return {"north_m": self.north_m, "east_m": self.east_m, "jitter_m": self.jitter_m}

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "placement_hint") -> PlacementHint:
        data = _check_keys(raw, field_name, allowed={"north_m", "east_m", "jitter_m"}, required=("north_m", "east_m"))
        return cls(
            north_m=_num(data["north_m"], f"{field_name}.north_m", low=-400.0, high=400.0),
            east_m=_num(data["east_m"], f"{field_name}.east_m", low=-400.0, high=400.0),
            jitter_m=_num(data.get("jitter_m", 10.0), f"{field_name}.jitter_m", low=0.0, high=100.0),
        )


@dataclass(frozen=True, slots=True)
class ObjectiveSpec:
    """One objective the drone has to find."""

    id: str
    description: str
    actor: ActorSpec
    motion: str = "static"
    distance_m: tuple[float, float] = (20.0, 70.0)
    placement_hint: PlacementHint | None = None
    success: SuccessRule = field(default_factory=SuccessRule)

    @property
    def is_dynamic(self) -> bool:
        return self.motion in MOVING_MOTIONS

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "description": self.description,
            "actor": self.actor.to_dict(),
            "motion": self.motion,
            "distance_m": list(self.distance_m),
            "success": self.success.to_dict(),
        }
        if self.placement_hint is not None:
            out["placement_hint"] = self.placement_hint.to_dict()
        return out

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "objective") -> ObjectiveSpec:
        data = _check_keys(
            raw,
            field_name,
            allowed={"id", "description", "actor", "motion", "distance_m", "placement_hint", "success"},
            required=("id", "description", "actor"),
        )
        obj_id = _id(data["id"], f"{field_name}.id")
        if obj_id in RESERVED_ACTOR_NAMES:
            raise ValueError(f"{field_name}.id cannot use reserved name {obj_id!r}")
        desc = _text(data["description"], f"{field_name}.description")
        actor = ActorSpec.from_dict(data["actor"], field_name=f"{field_name}.actor")
        motion = _text(data.get("motion", "static"), f"{field_name}.motion", MOTIONS)
        if actor.kind == "prop" and motion in MOVING_MOTIONS:
            raise ValueError(f"{field_name}: prop actor {obj_id!r} cannot use moving motion {motion!r}")
        low, high = _pair(data.get("distance_m", [20.0, 70.0]), f"{field_name}.distance_m", low=5.0, high=350.0)
        if low >= high:
            raise ValueError(f"{field_name}.distance_m requires min < max")
        hint = None
        if data.get("placement_hint") is not None:
            hint = PlacementHint.from_dict(data["placement_hint"], field_name=f"{field_name}.placement_hint")
        success = SuccessRule.from_dict(data.get("success", {}), field_name=f"{field_name}.success")
        return cls(
            id=obj_id,
            description=desc,
            actor=actor,
            motion=motion,
            distance_m=(low, high),
            placement_hint=hint,
            success=success,
        )


@dataclass(frozen=True, slots=True)
class LookAlikeSpec:
    """Distractor placed near an objective (or in the search area) to make search harder."""

    id: str
    description: str
    actor: ActorSpec
    motion: str = "static"
    near_objective: str | None = None
    near_distance_m: tuple[float, float] = (6.0, 25.0)
    distance_m: tuple[float, float] = (15.0, 80.0)

    @property
    def is_dynamic(self) -> bool:
        return self.motion in MOVING_MOTIONS

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "description": self.description,
            "actor": self.actor.to_dict(),
            "motion": self.motion,
            "distance_m": list(self.distance_m),
        }
        if self.near_objective is not None:
            out["near_objective"] = self.near_objective
            out["near_distance_m"] = list(self.near_distance_m)
        return out

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "look_alike") -> LookAlikeSpec:
        data = _check_keys(
            raw,
            field_name,
            allowed={"id", "description", "actor", "motion", "near_objective", "near_distance_m", "distance_m"},
            required=("id", "description", "actor"),
        )
        lid = _id(data["id"], f"{field_name}.id")
        if lid in RESERVED_ACTOR_NAMES:
            raise ValueError(f"{field_name}.id cannot use reserved name {lid!r}")
        desc = _text(data["description"], f"{field_name}.description")
        actor = ActorSpec.from_dict(data["actor"], field_name=f"{field_name}.actor")
        motion = _text(data.get("motion", "static"), f"{field_name}.motion", MOTIONS)
        if actor.kind == "prop" and motion in MOVING_MOTIONS:
            raise ValueError(f"{field_name}: prop actor {lid!r} cannot use moving motion {motion!r}")
        near_obj = None if data.get("near_objective") is None else _id(data["near_objective"], f"{field_name}.near_objective")
        n_low, n_high = _pair(data.get("near_distance_m", [6.0, 25.0]), f"{field_name}.near_distance_m", low=3.0, high=120.0)
        if n_low >= n_high:
            raise ValueError(f"{field_name}.near_distance_m requires min < max")
        d_low, d_high = _pair(data.get("distance_m", [15.0, 80.0]), f"{field_name}.distance_m", low=5.0, high=350.0)
        if d_low >= d_high:
            raise ValueError(f"{field_name}.distance_m requires min < max")
        return cls(
            id=lid,
            description=desc,
            actor=actor,
            motion=motion,
            near_objective=near_obj,
            near_distance_m=(n_low, n_high),
            distance_m=(d_low, d_high),
        )


@dataclass(frozen=True, slots=True)
class MissionSpec:
    """Saved, replayable mission definition produced by the objective generator agent."""

    id: str
    prompt: str
    task: str
    difficulty: str
    place: PlaceSpec
    environment: EnvironmentSpec
    timing: TimingSpec
    objectives: tuple[ObjectiveSpec, ...]
    look_alikes: tuple[LookAlikeSpec, ...] = ()
    difficulty_factors: tuple[str, ...] = ()
    notes: str = ""
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": self.version,
            "id": self.id,
            "prompt": self.prompt,
            "task": self.task,
            "difficulty": self.difficulty,
            "difficulty_factors": list(self.difficulty_factors),
            "place": self.place.to_dict(),
            "environment": self.environment.to_dict(),
            "timing": self.timing.to_dict(),
            "objectives": [obj.to_dict() for obj in self.objectives],
            "look_alikes": [la.to_dict() for la in self.look_alikes],
        }
        if self.notes:
            out["notes"] = self.notes
        return out

    @classmethod
    def from_dict(cls, raw: Any, *, field_name: str = "mission") -> MissionSpec:
        data = _check_keys(
            raw,
            field_name,
            allowed={
                "version",
                "id",
                "prompt",
                "task",
                "difficulty",
                "difficulty_factors",
                "place",
                "environment",
                "timing",
                "objectives",
                "look_alikes",
                "notes",
            },
            required=("id", "prompt", "task", "difficulty", "place", "objectives"),
        )
        version = _int(data.get("version", 1), f"{field_name}.version", low=1, high=1)
        mid = _id(data["id"], f"{field_name}.id")
        prompt = _text(data["prompt"], f"{field_name}.prompt")
        task = _text(data["task"], f"{field_name}.task")
        difficulty = _text(data["difficulty"], f"{field_name}.difficulty", DIFFICULTIES)
        place = PlaceSpec.from_dict(data["place"], field_name=f"{field_name}.place")
        env = EnvironmentSpec.from_dict(data.get("environment", {}), field_name=f"{field_name}.environment")
        timing = TimingSpec.from_dict(data.get("timing", {}), field_name=f"{field_name}.timing")

        raw_objs = data["objectives"]
        if not isinstance(raw_objs, list) or not raw_objs:
            raise ValueError(f"{field_name}.objectives must be a non-empty list")
        objectives = tuple(
            ObjectiveSpec.from_dict(item, field_name=f"{field_name}.objectives[{i}]")
            for i, item in enumerate(raw_objs)
        )
        raw_las = data.get("look_alikes", [])
        if not isinstance(raw_las, list):
            raise ValueError(f"{field_name}.look_alikes must be a list")
        look_alikes = tuple(
            LookAlikeSpec.from_dict(item, field_name=f"{field_name}.look_alikes[{i}]")
            for i, item in enumerate(raw_las)
        )

        # Unique actor IDs and total GTA actor limit.
        seen_ids: set[str] = set()
        obj_ids: set[str] = set()
        for obj in objectives:
            if obj.id in seen_ids:
                raise ValueError(f"{field_name} has duplicate actor id {obj.id!r}")
            seen_ids.add(obj.id)
            obj_ids.add(obj.id)
        for la in look_alikes:
            if la.id in seen_ids:
                raise ValueError(f"{field_name} has duplicate actor id {la.id!r}")
            seen_ids.add(la.id)
            if la.near_objective is not None and la.near_objective not in obj_ids:
                raise ValueError(
                    f"{field_name}.look_alikes: {la.id!r} references unknown objective {la.near_objective!r}"
                )
        if len(seen_ids) > MAX_GTA_ACTORS:
            raise ValueError(f"{field_name} has {len(seen_ids)} actors; GTA mod allows at most {MAX_GTA_ACTORS}")

        factors_raw = data.get("difficulty_factors", [])
        if not isinstance(factors_raw, list) or any(not isinstance(item, str) or not item.strip() for item in factors_raw):
            raise ValueError(f"{field_name}.difficulty_factors must be a list of non-empty strings")
        notes_raw = data.get("notes", "")
        if not isinstance(notes_raw, str):
            raise ValueError(f"{field_name}.notes must be a string")
        return cls(
            id=mid,
            prompt=prompt,
            task=task,
            difficulty=difficulty,
            place=place,
            environment=env,
            timing=timing,
            objectives=objectives,
            look_alikes=look_alikes,
            difficulty_factors=tuple(item.strip() for item in factors_raw),
            notes=notes_raw.strip(),
            version=version,
        )


@dataclass(frozen=True, slots=True)
class PlacedActorRecord:
    """One actor (objective or look-alike) realized with concrete coordinates for a seed."""

    id: str
    role: str  # "objective" | "look_alike"
    description: str
    actor: ActorSpec
    motion: str
    north_m: float
    east_m: float
    heading_deg: float
    route: tuple[tuple[float, float], ...] = ()
    near_objective: str | None = None
    ground_up_m: float | None = None

    @property
    def is_dynamic(self) -> bool:
        return self.motion in MOVING_MOTIONS

    def to_gta_actor(self) -> dict[str, Any]:
        item: dict[str, Any] = {
            "name": self.id,
            "kind": self.actor.kind,
            "model": self.actor.model,
            "n": round(self.north_m, 3),
            "e": round(self.east_m, 3),
            "heading_deg": round(self.heading_deg % 360.0, 2),
            "behavior": self.motion,
        }
        if self.actor.components is not None:
            item["components"] = [list(row) for row in self.actor.components]
        if self.actor.color is not None:
            item["color"] = list(self.actor.color)
        if self.motion == "route":
            item["route"] = [[round(n, 3), round(e, 3)] for n, e in self.route]
        return item

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "role": self.role,
            "description": self.description,
            "actor": self.actor.to_dict(),
            "motion": self.motion,
            "north_m": round(self.north_m, 3),
            "east_m": round(self.east_m, 3),
            "heading_deg": round(self.heading_deg % 360.0, 2),
        }
        if self.route:
            out["route"] = [[round(n, 3), round(e, 3)] for n, e in self.route]
        if self.near_objective is not None:
            out["near_objective"] = self.near_objective
        if self.ground_up_m is not None:
            out["ground_up_m"] = round(self.ground_up_m, 3)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PlacedActorRecord:
        route_raw = raw.get("route") or []
        route = tuple((float(pt[0]), float(pt[1])) for pt in route_raw)
        return cls(
            id=str(raw["id"]),
            role=str(raw["role"]),
            description=str(raw["description"]),
            actor=ActorSpec.from_dict(raw["actor"]),
            motion=str(raw["motion"]),
            north_m=float(raw["north_m"]),
            east_m=float(raw["east_m"]),
            heading_deg=float(raw["heading_deg"]),
            route=route,
            near_objective=raw.get("near_objective"),
            ground_up_m=None if raw.get("ground_up_m") is None else float(raw["ground_up_m"]),
        )


@dataclass(frozen=True, slots=True)
class SeededMission:
    """Concrete realization of a MissionSpec for one deterministic seed."""

    mission: MissionSpec
    seed: int
    objectives: tuple[PlacedActorRecord, ...]
    look_alikes: tuple[PlacedActorRecord, ...]
    terrain_source: str = "bounds_only"

    @property
    def all_actors(self) -> tuple[PlacedActorRecord, ...]:
        return (*self.objectives, *self.look_alikes)

    def to_gta_request(self, trial_id: str) -> dict[str, Any]:
        req: dict[str, Any] = {
            "trial": trial_id,
            "origin": {
                "x": self.mission.place.x,
                "y": self.mission.place.y,
                "heading_deg": self.mission.place.heading_deg,
                "z": self.mission.place.z,
            },
            "ambient": self.mission.environment.ambient,
            "clear_radius_m": self.mission.place.radius_m,
            "actors": [actor.to_gta_actor() for actor in self.all_actors],
        }
        scene = self.mission.environment.to_scene_dict()
        if scene["weather"] is not None or scene["hour"] is not None or scene["freeze_time"]:
            req["scene"] = scene
        return req

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "mission_id": self.mission.id,
            "difficulty": self.mission.difficulty,
            "terrain_source": self.terrain_source,
            "place": self.mission.place.to_dict(),
            "environment": self.mission.environment.to_dict(),
            "timing": self.mission.timing.to_dict(),
            "objectives": [item.to_dict() for item in self.objectives],
            "look_alikes": [item.to_dict() for item in self.look_alikes],
        }


def dump_yaml(data: Mapping[str, Any]) -> str:
    return yaml.dump(dict(data), Dumper=_PlainDumper, sort_keys=False, allow_unicode=True)


def save_mission(mission: MissionSpec, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_yaml(mission.to_dict()), encoding="utf-8")
    return path


def load_mission(path: Path) -> MissionSpec:
    path = Path(path)
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueLoader)
    return MissionSpec.from_dict(raw, field_name=str(path))
