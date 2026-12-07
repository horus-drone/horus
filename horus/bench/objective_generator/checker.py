"""Automatic mission checker: ground/water/wall, drone reachability/LOS, prompt match, anti-cheat."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .geo import TerrainOracle
from .realize import MIN_ACTOR_SEPARATION_M, MIN_HOME_CLEARANCE_M, realize_mission
from .schema import (
    MAX_GTA_ACTORS,
    MOVING_MOTIONS,
    WEATHER_SET,
    MissionSpec,
    SeededMission,
)

NIGHT_HOURS = frozenset({20, 21, 22, 23, 0, 1, 2, 3, 4})
DAWN_HOURS = frozenset({5, 6, 7})
DAY_HOURS = frozenset({8, 9, 10, 11, 12, 13, 14, 15, 16, 17})
DUSK_HOURS = frozenset({17, 18, 19, 20})

RAIN_WEATHERS = frozenset({"RAIN", "THUNDER", "CLEARING"})
STORM_WEATHERS = frozenset({"THUNDER"})
FOG_WEATHERS = frozenset({"FOGGY", "SMOG"})
SNOW_WEATHERS = frozenset({"SNOW", "BLIZZARD", "SNOWLIGHT", "XMAS"})
CLEAR_WEATHERS = frozenset({"EXTRASUNNY", "CLEAR"})
CLOUDY_WEATHERS = frozenset({"OVERCAST", "CLOUDS"})

_COORD_LEAK_RE = re.compile(
    r"(?:(?:north|south|east|west)\s*[:=]?\s*-?\d+(?:\.\d+)?\s*m\b|"
    r"\b(?:x|y)\s*=\s*-?\d+(?:\.\d+)?\b|"
    r"\(\s*-?\d{2,4}(?:\.\d+)?\s*,\s*-?\d{2,4}(?:\.\d+)?\s*\))",
    re.IGNORECASE,
)

_DURATION_RE = re.compile(
    r"\b(?:track|follow|watch|keep\s+sight\s+of|monitor)\b[^.,;]{0,50}?\bfor\s+(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|min|mins|minute|minutes)\b",
    re.IGNORECASE,
)

_TIME_LIMIT_RE = re.compile(
    r"\b(?:within|under|in|limit\s+of|budget\s+of|max(?:imum)?)\s+(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|min|mins|minute|minutes)\b",
    re.IGNORECASE,
)

_COLORS = ("red", "blue", "green", "orange", "yellow", "white", "black", "dark")
_VEHICLE_WORDS = ("car", "hatchback", "sedan", "suv", "pickup", "truck", "van", "bus", "vehicle")
_PED_WORDS = ("person", "pedestrian", "hiker", "worker", "man", "woman", "people", "walker", "runner")
_ANIMAL_WORDS = ("dog", "deer", "cat", "animal")
_PROP_WORDS = ("bench", "rock", "box", "crate", "sign", "lamp")


@dataclass(frozen=True, slots=True)
class CheckIssue:
    """One problem found by the automatic mission checker."""

    code: str
    severity: str  # "error" | "warning"
    field: str
    message: str
    fix_hint: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "field": self.field,
            "message": self.message,
            "fix_hint": self.fix_hint,
        }


@dataclass(frozen=True, slots=True)
class CheckReport:
    """Result of checking a MissionSpec before running it in GTA V."""

    approved: bool
    issues: tuple[CheckIssue, ...]
    terrain_source: str
    seeds_checked: tuple[int, ...]

    @property
    def errors(self) -> tuple[CheckIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[CheckIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    def to_feedback_prompt(self) -> str:
        if self.approved:
            return "Mission approved with no blocking issues."
        lines = ["Fix the following issues in the mission file and return the full updated JSON:"]
        for idx, issue in enumerate(self.errors, 1):
            lines.append(f"{idx}. [{issue.code}] ({issue.field}): {issue.message} Hint: {issue.fix_hint}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "terrain_source": self.terrain_source,
            "seeds_checked": list(self.seeds_checked),
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [issue.to_dict() for issue in self.issues],
        }


def _has_word(text: str, words: Sequence[str]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) is not None for w in words)


def _check_prompt_match(mission: MissionSpec) -> list[CheckIssue]:
    issues: list[CheckIssue] = []
    prompt = mission.prompt.casefold()
    env = mission.environment

    # Time of day checks.
    if _has_word(prompt, ("night", "midnight", "nighttime", "dark")):
        if env.hour is None or env.hour not in NIGHT_HOURS:
            issues.append(CheckIssue(
                "prompt_time_mismatch",
                "error",
                "environment.hour",
                f"Prompt asks for night, but environment.hour is {env.hour!r}.",
                "Set environment.hour to a night hour (for example 22 or 23) and freeze_time to true.",
            ))
    elif _has_word(prompt, ("dawn", "sunrise")):
        if env.hour is None or env.hour not in DAWN_HOURS:
            issues.append(CheckIssue(
                "prompt_time_mismatch",
                "error",
                "environment.hour",
                f"Prompt asks for dawn, but environment.hour is {env.hour!r}.",
                "Set environment.hour to 5, 6, or 7.",
            ))
    elif _has_word(prompt, ("dusk", "sunset", "evening")):
        if env.hour is None or env.hour not in DUSK_HOURS:
            issues.append(CheckIssue(
                "prompt_time_mismatch",
                "error",
                "environment.hour",
                f"Prompt asks for dusk/evening, but environment.hour is {env.hour!r}.",
                "Set environment.hour to 18, 19, or 20.",
            ))
    elif _has_word(prompt, ("daytime", "noon", "midday", "afternoon", "daylight")):
        if env.hour is None or env.hour not in DAY_HOURS:
            issues.append(CheckIssue(
                "prompt_time_mismatch",
                "error",
                "environment.hour",
                f"Prompt asks for daytime, but environment.hour is {env.hour!r}.",
                "Set environment.hour between 9 and 16.",
            ))

    # Weather checks.
    if _has_word(prompt, ("storm", "thunder", "thunderstorm")):
        if env.weather not in STORM_WEATHERS:
            issues.append(CheckIssue(
                "prompt_weather_mismatch",
                "error",
                "environment.weather",
                f"Prompt asks for a storm, but environment.weather is {env.weather!r}.",
                "Set environment.weather to 'THUNDER'.",
            ))
    elif _has_word(prompt, ("rain", "rainy", "raining", "downpour")):
        if env.weather not in RAIN_WEATHERS:
            issues.append(CheckIssue(
                "prompt_weather_mismatch",
                "error",
                "environment.weather",
                f"Prompt asks for rain, but environment.weather is {env.weather!r}.",
                "Set environment.weather to 'RAIN' or 'THUNDER'.",
            ))
    elif _has_word(prompt, ("fog", "foggy", "mist", "misty")):
        if env.weather not in FOG_WEATHERS:
            issues.append(CheckIssue(
                "prompt_weather_mismatch",
                "error",
                "environment.weather",
                f"Prompt asks for fog, but environment.weather is {env.weather!r}.",
                "Set environment.weather to 'FOGGY' or 'SMOG'.",
            ))
    elif _has_word(prompt, ("snow", "snowy", "blizzard")):
        if env.weather not in SNOW_WEATHERS:
            issues.append(CheckIssue(
                "prompt_weather_mismatch",
                "error",
                "environment.weather",
                f"Prompt asks for snow, but environment.weather is {env.weather!r}.",
                "Set environment.weather to 'SNOW', 'SNOWLIGHT', or 'BLIZZARD'.",
            ))
    elif _has_word(prompt, ("sunny", "clear")):
        if env.weather not in CLEAR_WEATHERS:
            issues.append(CheckIssue(
                "prompt_weather_mismatch",
                "error",
                "environment.weather",
                f"Prompt asks for clear/sunny weather, but environment.weather is {env.weather!r}.",
                "Set environment.weather to 'EXTRASUNNY' or 'CLEAR'.",
            ))
    elif _has_word(prompt, ("overcast", "cloudy")):
        if env.weather not in CLOUDY_WEATHERS:
            issues.append(CheckIssue(
                "prompt_weather_mismatch",
                "error",
                "environment.weather",
                f"Prompt asks for overcast/cloudy weather, but environment.weather is {env.weather!r}.",
                "Set environment.weather to 'OVERCAST' or 'CLOUDS'.",
            ))

    # Crowds / traffic ambient check.
    if _has_word(prompt, ("crowded", "crowds", "traffic", "busy")):
        if env.ambient != "live":
            issues.append(CheckIssue(
                "prompt_ambient_mismatch",
                "error",
                "environment.ambient",
                "Prompt mentions crowds or traffic, but environment.ambient is 'controlled'.",
                "Set environment.ambient to 'live'.",
            ))
    elif _has_word(prompt, ("no traffic", "empty streets", "controlled")):
        if env.ambient != "controlled":
            issues.append(CheckIssue(
                "prompt_ambient_mismatch",
                "error",
                "environment.ambient",
                "Prompt asks for controlled/empty surroundings, but environment.ambient is 'live'.",
                "Set environment.ambient to 'controlled'.",
            ))

    # Explicit difficulty cue.
    for diff in ("easy", "medium", "hard"):
        if re.search(rf"\b{diff}\b", prompt) and not re.search(rf"\bnot\s+{diff}\b", prompt):
            if mission.difficulty != diff:
                issues.append(CheckIssue(
                    "prompt_difficulty_mismatch",
                    "error",
                    "difficulty",
                    f"Prompt explicitly mentions {diff!r}, but mission difficulty is {mission.difficulty!r}.",
                    f"Set difficulty to {diff!r} and adjust look-alikes, motion, or environment to match.",
                ))
            break

    # Motion cues.
    if _has_word(prompt, ("moving", "walking", "driving", "dynamic", "wandering", "patrolling", "fleeing")):
        if not any(obj.is_dynamic for obj in mission.objectives):
            issues.append(CheckIssue(
                "prompt_motion_mismatch",
                "error",
                "objectives",
                "Prompt asks for a moving objective, but all objectives are static/idle.",
                "Set motion to 'route' or 'wander' on the moving objective.",
            ))
    elif _has_word(prompt, ("parked", "stationary", "static")) and not _has_word(prompt, ("track", "follow")):
        if all(obj.is_dynamic for obj in mission.objectives):
            issues.append(CheckIssue(
                "prompt_motion_mismatch",
                "error",
                "objectives",
                "Prompt asks for a parked/static objective, but every objective is moving.",
                "Set motion to 'static' on the parked objective.",
            ))

    # Tracking duration cue ("track ... for 30 seconds").
    dur_match = _DURATION_RE.search(prompt)
    if dur_match:
        val = float(dur_match.group(1))
        unit = dur_match.group(2).casefold()
        expected_s = val * 60.0 if unit.startswith("min") else val
        if not any(
            obj.success.timing == "track"
            and obj.success.duration_s is not None
            and abs(obj.success.duration_s - expected_s) <= max(1.0, expected_s * 0.1)
            for obj in mission.objectives
        ):
            issues.append(CheckIssue(
                "prompt_tracking_mismatch",
                "error",
                "objectives.success",
                f"Prompt asks to track for {expected_s:g} s, but no objective has timing='track' with duration_s={expected_s:g}.",
                f"Set success.timing='track' and success.duration_s={expected_s:g} on the tracked objective.",
            ))

    # Timed vs untimed cues.
    if _has_word(prompt, ("untimed", "no time limit", "without a time limit")):
        if mission.timing.timed:
            issues.append(CheckIssue(
                "prompt_timing_mode_mismatch",
                "error",
                "timing",
                "Prompt asks for an untimed mission, but timing.timed is true.",
                "Set timing.timed to false and timing.budget_sim_s to null.",
            ))
    else:
        limit_match = _TIME_LIMIT_RE.search(prompt)
        if limit_match and not dur_match:
            val = float(limit_match.group(1))
            unit = limit_match.group(2).casefold()
            expected_s = val * 60.0 if unit.startswith("min") else val
            if not mission.timing.timed or mission.timing.budget_sim_s is None or abs(mission.timing.budget_sim_s - expected_s) > max(5.0, expected_s * 0.1):
                issues.append(CheckIssue(
                    "prompt_budget_mismatch",
                    "error",
                    "timing.budget_sim_s",
                    f"Prompt sets a time limit of {expected_s:g} s, but mission timing is {mission.timing.to_dict()}.",
                    f"Set timing.timed=true and timing.budget_sim_s={expected_s:g}.",
                ))

    # Entity category cues.
    kinds = {obj.actor.kind for obj in mission.objectives}
    obj_text = " ".join(
        f"{obj.id} {obj.description} {obj.actor.catalog_id or ''} {obj.actor.model}"
        for obj in mission.objectives
    ).casefold()
    if _has_word(prompt, _VEHICLE_WORDS) and "vehicle" not in kinds:
        issues.append(CheckIssue(
            "prompt_entity_mismatch",
            "error",
            "objectives",
            "Prompt mentions a vehicle, but no objective has actor.kind='vehicle'.",
            "Include a vehicle objective matching the prompt.",
        ))
    if _has_word(prompt, _PED_WORDS) and "ped" not in kinds:
        issues.append(CheckIssue(
            "prompt_entity_mismatch",
            "error",
            "objectives",
            "Prompt mentions a person, but no objective has actor.kind='ped'.",
            "Include a ped objective matching the prompt.",
        ))
    if _has_word(prompt, _ANIMAL_WORDS) and not any(w in obj_text for w in _ANIMAL_WORDS):
        issues.append(CheckIssue(
            "prompt_entity_mismatch",
            "error",
            "objectives",
            "Prompt mentions an animal, but no objective describes an animal.",
            "Include a matching animal ped objective (for example dog, deer, or cat).",
        ))
    if _has_word(prompt, _PROP_WORDS) and "prop" not in kinds and not any(w in obj_text for w in _PROP_WORDS):
        issues.append(CheckIssue(
            "prompt_entity_mismatch",
            "error",
            "objectives",
            "Prompt mentions a prop/object, but no objective matches it.",
            "Include a matching prop objective.",
        ))
    for color in _COLORS:
        if re.search(rf"\b{color}\b", prompt) and color not in obj_text:
            issues.append(CheckIssue(
                "prompt_color_mismatch",
                "error",
                "objectives",
                f"Prompt specifies color {color!r}, which does not appear in any objective description or model.",
                f"Ensure the matching objective describes and uses a {color} actor/color.",
            ))

    return issues


def _check_anti_cheat(mission: MissionSpec) -> list[CheckIssue]:
    issues: list[CheckIssue] = []
    task = mission.task
    if _COORD_LEAK_RE.search(task):
        issues.append(CheckIssue(
            "task_leaks_coordinates",
            "error",
            "task",
            "The drone task text appears to include raw ground-truth coordinates.",
            "Rewrite mission.task in plain words without exact GTA or NED coordinates.",
        ))
    low = task.casefold()
    if "objective paper" in low or "look-alike" in low or "lookalike" in low or "distractor" in low:
        issues.append(CheckIssue(
            "task_leaks_spoiler",
            "error",
            "task",
            "The drone task text mentions the objective paper or look-alikes/distractors.",
            "Keep mission.task focused strictly on what the drone should find, without spoiling look-alikes.",
        ))
    for la in mission.look_alikes:
        if re.search(rf"\b{re.escape(la.id)}\b", task):
            issues.append(CheckIssue(
                "task_leaks_actor_id",
                "error",
                "task",
                f"The drone task text reveals look-alike actor id {la.id!r}.",
                "Remove internal actor IDs from mission.task.",
            ))
    return issues


def _check_seeded_geometry(
    seeded: SeededMission,
    terrain: TerrainOracle,
) -> list[CheckIssue]:
    issues: list[CheckIssue] = []
    place = seeded.mission.place

    # 1. Home origin check.
    home_cls = terrain.classify_gta_xy(place.x, place.y)
    if home_cls.status in ("water", "unsurveyed", "wall"):
        issues.append(CheckIssue(
            f"origin_{home_cls.status}",
            "error",
            "place",
            f"Mission origin ({place.x:g}, {place.y:g}) is on {home_cls.status} ground.",
            "Choose a solid, surveyed, flat GTA V origin away from water and vertical walls.",
        ))

    # 2. Check every actor and route waypoint.
    coords: list[tuple[str, float, float]] = []
    for actor in seeded.all_actors:
        dist_home = math.hypot(actor.north_m, actor.east_m)
        if dist_home < MIN_HOME_CLEARANCE_M - 1e-6:
            issues.append(CheckIssue(
                "actor_too_close_to_home",
                "error",
                f"actors.{actor.id}",
                f"Actor {actor.id!r} (seed {seeded.seed}) is only {dist_home:.1f} m from home.",
                f"Increase distance_m lower bound to at least {MIN_HOME_CLEARANCE_M:g} m.",
            ))
        if dist_home > place.radius_m:
            issues.append(CheckIssue(
                "actor_outside_radius",
                "error",
                f"actors.{actor.id}",
                f"Actor {actor.id!r} (seed {seeded.seed}) is outside place.radius_m ({place.radius_m:g} m).",
                "Keep distance_m and placement_hint inside place.radius_m.",
            ))
        cls = terrain.classify_local(actor.north_m, actor.east_m, place.x, place.y, place.heading_deg)
        if cls.status in ("water", "unsurveyed", "wall"):
            issues.append(CheckIssue(
                f"actor_on_{cls.status}",
                "error",
                f"actors.{actor.id}",
                f"Actor {actor.id!r} (seed {seeded.seed}) lands on {cls.status} at N={actor.north_m:.1f}, E={actor.east_m:.1f}.",
                "Adjust place or placement_hint so every actor stands on solid open ground.",
            ))
        for wp_idx, (wn, we) in enumerate(actor.route):
            wp_cls = terrain.classify_local(wn, we, place.x, place.y, place.heading_deg)
            if wp_cls.status in ("water", "unsurveyed", "wall"):
                issues.append(CheckIssue(
                    f"route_on_{wp_cls.status}",
                    "error",
                    f"actors.{actor.id}.route[{wp_idx}]",
                    f"Route waypoint {wp_idx} of {actor.id!r} lands on {wp_cls.status}.",
                    "Move the area to wider solid ground or reduce route radius.",
                ))
        for other_id, on, oe in coords:
            sep = math.hypot(actor.north_m - on, actor.east_m - oe)
            if sep < MIN_ACTOR_SEPARATION_M - 0.5:
                issues.append(CheckIssue(
                    "actors_overlap",
                    "error",
                    f"actors.{actor.id}",
                    f"Actors {actor.id!r} and {other_id!r} are only {sep:.1f} m apart.",
                    "Increase search radius or widen actor distance bands.",
                ))
        coords.append((actor.id, actor.north_m, actor.east_m))

    # 3. Reachability and line of sight for every objective.
    for obj in seeded.objectives:
        reachable, reach_msg = terrain.check_aerial_reachability(
            obj.north_m, obj.east_m, place.x, place.y, place.heading_deg
        )
        if not reachable:
            issues.append(CheckIssue(
                "objective_unreachable",
                "error",
                f"objectives.{obj.id}",
                f"Drone cannot reach objective {obj.id!r}: {reach_msg}.",
                "Choose a location with surveyed aerial clearance from home to the objective.",
            ))
        visible, vis_msg = terrain.check_line_of_sight(
            obj.north_m, obj.east_m, place.x, place.y, place.heading_deg
        )
        if not visible:
            issues.append(CheckIssue(
                "objective_not_visible",
                "error",
                f"objectives.{obj.id}",
                f"Drone has no clear line of sight to objective {obj.id!r}: {vis_msg}.",
                "Move the objective away from enclosed roofs or tight canyon walls.",
            ))

    # 4. Verify serialized GTA request conforms to BenchRequest rules.
    req = seeded.to_gta_request(f"check-{seeded.seed}")
    if len(req["actors"]) > MAX_GTA_ACTORS:
        issues.append(CheckIssue(
            "too_many_actors",
            "error",
            "actors",
            f"Mission produces {len(req['actors'])} GTA actors (max {MAX_GTA_ACTORS}).",
            f"Reduce total objectives plus look-alikes to at most {MAX_GTA_ACTORS}.",
        ))
    scene = req.get("scene")
    if scene and scene.get("weather") is not None and scene["weather"] not in WEATHER_SET:
        issues.append(CheckIssue(
            "invalid_weather",
            "error",
            "environment.weather",
            f"Unsupported GTA weather {scene['weather']!r}.",
            "Use one of HorusGta's weather names (for example CLEAR, RAIN, FOGGY, THUNDER).",
        ))
    return issues


def check_mission(
    mission: MissionSpec,
    *,
    terrain: TerrainOracle | None = None,
    check_seeds: Sequence[int] = (1,),
    extra_check: Callable[[MissionSpec], Sequence[CheckIssue]] | None = None,
) -> CheckReport:
    """Run all automatic checks on a MissionSpec and return a structured CheckReport."""
    oracle = terrain if terrain is not None else TerrainOracle(None)
    issues: list[CheckIssue] = []

    issues.extend(_check_prompt_match(mission))
    issues.extend(_check_anti_cheat(mission))

    seeds = tuple(int(s) for s in check_seeds) if check_seeds else (1,)
    for seed in seeds:
        try:
            seeded = realize_mission(mission, seed, terrain=oracle)
        except ValueError as exc:
            issues.append(CheckIssue(
                "placement_failed",
                "error",
                "place",
                f"Seed {seed}: {exc}.",
                "Pick a larger or flatter solid-ground area, or widen distance_m bands.",
            ))
            continue
        issues.extend(_check_seeded_geometry(seeded, oracle))

    if extra_check is not None:
        issues.extend(extra_check(mission))

    # Deduplicate identical (code, field, message) rows while preserving order.
    deduped: list[CheckIssue] = []
    seen: set[tuple[str, str, str]] = set()
    for issue in issues:
        key = (issue.code, issue.field, issue.message)
        if key not in seen:
            seen.add(key)
            deduped.append(issue)

    approved = not any(issue.severity == "error" for issue in deduped)
    return CheckReport(
        approved=approved,
        issues=tuple(deduped),
        terrain_source=oracle.source,
        seeds_checked=seeds,
    )
