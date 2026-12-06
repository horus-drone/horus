"""Mission builder agents (LLM and offline heuristic) with checker-driven revision loop."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol, Sequence

from horus.bench.catalog import load_catalog

from .checker import CheckReport, check_mission
from .geo import GTA_GAZETTEER, GtaLocation, TerrainOracle
from .schema import (
    WEATHER_TYPES,
    ActorSpec,
    EnvironmentSpec,
    LookAlikeSpec,
    MissionSpec,
    ObjectiveSpec,
    PlaceSpec,
    SuccessRule,
    TimingSpec,
)


class MissionBuilderAgent(Protocol):
    """Protocol for an agent that builds or revises a MissionSpec from a plain-language prompt."""

    def build(
        self,
        prompt: str,
        *,
        feedback: CheckReport | None = None,
        previous: MissionSpec | None = None,
    ) -> MissionSpec: ...


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Outcome of running the mission builder + automatic checker loop."""

    mission: MissionSpec
    report: CheckReport
    rounds: int
    history: tuple[dict[str, Any], ...]


def _slug(text: str, max_len: int = 36) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:6]
    head = cleaned[:max_len].strip("_") or "mission"
    return f"{head}_{digest}"


def _has_any(text: str, words: Sequence[str]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) is not None for w in words)


def _pick_location(prompt: str, *, exclude_ids: set[str] = frozenset()) -> GtaLocation:
    low = prompt.casefold()
    keyword_tags = (
        (("gas station", "fuel", "petrol", "service station"), "gas_station"),
        (("airport", "runway", "tarmac", "hangar"), "airport"),
        (("dock", "docks", "port", "harbor", "harbour", "container"), "docks"),
        (("beach", "boardwalk", "pier", "shore", "coast"), "beach"),
        (("forest", "woods", "trees", "timber", "wilderness"), "forest"),
        (("mountain", "chiliad", "trail", "hill", "hills"), "mountain"),
        (("desert", "sandy shores", "alamo"), "desert"),
        (("farm", "farmland", "field", "barn", "countryside", "rural"), "farm"),
        (("industrial", "warehouse", "alley", "factory"), "industrial"),
        (("park", "lake", "plaza", "square"), "park"),
        (("highway", "freeway", "road"), "highway"),
        (("city", "urban", "downtown", "street"), "city"),
    )
    wanted_tags: list[str] = []
    for keywords, tag in keyword_tags:
        if any(kw in low for kw in keywords):
            wanted_tags.append(tag)

    candidates = [loc for loc in GTA_GAZETTEER if loc.id not in exclude_ids] or list(GTA_GAZETTEER)

    # Check direct name match first.
    for loc in candidates:
        if loc.name.casefold() in low or loc.id.replace("_", " ") in low:
            return loc

    if wanted_tags:
        scored = sorted(
            candidates,
            key=lambda loc: (sum(tag in loc.tags for tag in wanted_tags), loc.id),
            reverse=True,
        )
        if any(tag in scored[0].tags for tag in wanted_tags):
            return scored[0]

    idx = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16) % len(candidates)
    return candidates[idx]


def _pick_environment(prompt: str, difficulty: str) -> EnvironmentSpec:
    low = prompt.casefold()
    # Weather
    if _has_any(low, ("storm", "thunder", "thunderstorm")):
        weather = "THUNDER"
    elif _has_any(low, ("rain", "rainy", "raining", "downpour")):
        weather = "RAIN"
    elif _has_any(low, ("fog", "foggy", "mist", "misty")):
        weather = "FOGGY"
    elif _has_any(low, ("snow", "snowy", "blizzard")):
        weather = "SNOW"
    elif _has_any(low, ("overcast", "cloudy")):
        weather = "OVERCAST"
    elif _has_any(low, ("sunny", "clear")):
        weather = "CLEAR"
    elif difficulty == "hard":
        weather = "OVERCAST"
    else:
        weather = "CLEAR"

    # Hour
    if _has_any(low, ("night", "midnight", "nighttime", "dark")):
        hour = 22
    elif _has_any(low, ("dawn", "sunrise")):
        hour = 6
    elif _has_any(low, ("dusk", "sunset", "evening")):
        hour = 19
    elif _has_any(low, ("daytime", "noon", "midday", "afternoon", "daylight")):
        hour = 13
    elif difficulty == "hard":
        hour = 19
    else:
        hour = 12

    # Ambient crowds & traffic
    if _has_any(low, ("crowded", "crowds", "traffic", "busy")):
        ambient = "live"
    elif _has_any(low, ("no traffic", "empty streets", "controlled")):
        ambient = "controlled"
    elif difficulty == "hard":
        ambient = "live"
    else:
        ambient = "controlled"

    return EnvironmentSpec(weather=weather, hour=hour, freeze_time=True, ambient=ambient)


def _pick_timing(prompt: str, difficulty: str) -> TimingSpec:
    low = prompt.casefold()
    if _has_any(low, ("untimed", "no time limit", "without a time limit")):
        return TimingSpec(timed=False, budget_sim_s=None)
    # Check explicit time limit (excluding "track ... for N seconds").
    track_match = re.search(
        r"\b(?:track|follow|watch|monitor)\b[^.,;]{0,50}?\bfor\s+(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|min|mins|minute|minutes)\b",
        low,
    )
    limit_match = re.search(
        r"\b(?:within|under|in|limit\s+of|budget\s+of|max(?:imum)?)\s+(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|min|mins|minute|minutes)\b",
        low,
    )
    if limit_match and not track_match:
        val = float(limit_match.group(1))
        unit = limit_match.group(2)
        budget = val * 60.0 if unit.startswith("min") else val
        return TimingSpec(timed=True, budget_sim_s=max(30.0, budget))
    default_budget = {"easy": 180.0, "medium": 240.0, "hard": 300.0}[difficulty]
    return TimingSpec(timed=True, budget_sim_s=default_budget)


def _extract_track_duration(prompt: str) -> float | None:
    match = re.search(
        r"\b(?:track|follow|watch|monitor)\b[^.,;]{0,50}?\bfor\s+(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|min|mins|minute|minutes)\b",
        prompt.casefold(),
    )
    if not match:
        return None
    val = float(match.group(1))
    return val * 60.0 if match.group(2).startswith("min") else val


def _pick_difficulty(prompt: str) -> str:
    low = prompt.casefold()
    for diff in ("hard", "medium", "easy"):
        if re.search(rf"\b{diff}\b", low) and not re.search(rf"\bnot\s+{diff}\b", low):
            return diff
    score = 0
    if _has_any(low, ("night", "rain", "fog", "storm", "snow", "dusk")):
        score += 1
    if _has_any(low, ("moving", "walking", "driving", "dynamic", "track", "follow")):
        score += 1
    if _has_any(low, ("crowded", "crowds", "traffic", "busy", "look-alike", "lookalike")):
        score += 1
    if score >= 2:
        return "hard"
    if score == 1:
        return "medium"
    return "easy"


def _build_objectives_and_look_alikes(
    prompt: str,
    difficulty: str,
    radius_m: float,
) -> tuple[tuple[ObjectiveSpec, ...], tuple[LookAlikeSpec, ...]]:
    low = prompt.casefold()
    track_s = _extract_track_duration(prompt)
    wants_moving = track_s is not None or _has_any(low, ("moving", "walking", "driving", "dynamic", "wandering", "patrolling"))
    wants_static = _has_any(low, ("parked", "static", "stationary")) and not wants_moving
    default_motion = "route" if wants_moving else ("static" if wants_static else ("route" if difficulty == "hard" else "static"))

    band_hi = min(75.0, radius_m - 10.0)
    band_lo = min(20.0, band_hi - 10.0)
    band = (band_lo, band_hi)

    objectives: list[ObjectiveSpec] = []
    look_alikes: list[LookAlikeSpec] = []

    def add_pair(
        oid: str,
        desc: str,
        actor: ActorSpec,
        motion: str,
        success: SuccessRule,
        distractor_actors: Sequence[tuple[str, ActorSpec]],
    ) -> None:
        objectives.append(ObjectiveSpec(
            id=oid,
            description=desc,
            actor=actor,
            motion=motion,
            distance_m=band,
            success=success,
        ))
        n_la = {"easy": 0, "medium": 1, "hard": 2}[difficulty]
        for idx in range(min(n_la, len(distractor_actors))):
            d_desc, d_actor = distractor_actors[idx]
            d_motion = motion if d_actor.kind != "prop" else "static"
            look_alikes.append(LookAlikeSpec(
                id=f"{oid}_lookalike_{idx + 1}",
                description=d_desc,
                actor=d_actor,
                motion=d_motion,
                near_objective=oid,
                near_distance_m=(7.0, 22.0),
                distance_m=band,
            ))

    # Vehicle match
    if _has_any(low, ("car", "hatchback", "sedan", "suv", "pickup", "truck", "van", "bus", "vehicle")):
        if _has_any(low, ("red",)):
            actor = ActorSpec.from_catalog("hatchback_red")
            desc = "red hatchback car"
            distractors = [
                ("blue hatchback car", ActorSpec.from_catalog("hatchback_blue")),
                ("compact sedan", ActorSpec.from_catalog("sedan")),
            ]
        elif _has_any(low, ("blue",)):
            actor = ActorSpec.from_catalog("hatchback_blue")
            desc = "blue hatchback car"
            distractors = [
                ("red hatchback car", ActorSpec.from_catalog("hatchback_red")),
                ("compact sedan", ActorSpec.from_catalog("sedan")),
            ]
        elif _has_any(low, ("bus",)):
            actor = ActorSpec.from_catalog("bus")
            desc = "city bus"
            distractors = [
                ("box truck", ActorSpec.from_catalog("box_truck")),
                ("delivery van", ActorSpec.from_catalog("delivery_truck")),
            ]
        elif _has_any(low, ("truck", "delivery", "van")):
            actor = ActorSpec.from_catalog("delivery_truck")
            desc = "delivery truck"
            distractors = [
                ("box truck", ActorSpec.from_catalog("box_truck")),
                ("pickup truck", ActorSpec.from_catalog("pickup")),
            ]
        elif _has_any(low, ("suv",)):
            actor = ActorSpec.from_catalog("suv")
            desc = "SUV"
            distractors = [
                ("pickup truck", ActorSpec.from_catalog("pickup")),
                ("sedan", ActorSpec.from_catalog("sedan")),
            ]
        else:
            actor = ActorSpec.from_catalog("sedan")
            desc = "sedan car"
            distractors = [
                ("red hatchback", ActorSpec.from_catalog("hatchback_red")),
                ("blue hatchback", ActorSpec.from_catalog("hatchback_blue")),
            ]
        color_prefix = next((c for c in ("yellow", "white", "black", "green", "orange", "dark") if _has_any(low, (c,))), None)
        if color_prefix and color_prefix not in desc:
            color_map = {"yellow": (89, 89), "white": (111, 111), "black": (0, 0), "green": (53, 53), "orange": (38, 38), "dark": (1, 1)}
            actor = ActorSpec(kind="vehicle", model=actor.model, color=color_map[color_prefix])
            desc = f"{color_prefix} {desc}"
        rule = SuccessRule(
            proof="either",
            timing="track" if track_s is not None and not _has_any(low, ("person", "pedestrian", "dog")) else "sighting",
            duration_s=track_s if track_s is not None and not _has_any(low, ("person", "pedestrian", "dog")) else None,
            accuracy_m=6.0,
        )
        add_pair("target_vehicle", desc, actor, "static" if _has_any(low, ("parked",)) else default_motion, rule, distractors)

    # Person match
    if _has_any(low, ("person", "pedestrian", "hiker", "worker", "man", "woman", "people", "walker")):
        if _has_any(low, ("orange",)):
            actor = ActorSpec.from_catalog("person_orange")
            desc = "person in orange"
            distractors = [
                ("person in a high-visibility vest", ActorSpec.from_catalog("person_hivis")),
                ("person in a blue shirt", ActorSpec.from_catalog("person_blue")),
            ]
        elif _has_any(low, ("green",)):
            actor = ActorSpec.from_catalog("person_green")
            desc = "person in a green shirt"
            distractors = [
                ("person in a blue shirt", ActorSpec.from_catalog("person_blue")),
                ("person in dark clothes", ActorSpec.from_catalog("person_dark")),
            ]
        elif _has_any(low, ("blue",)):
            actor = ActorSpec.from_catalog("person_blue")
            desc = "person in a blue shirt"
            distractors = [
                ("person in a green shirt", ActorSpec.from_catalog("person_green")),
                ("person in dark clothes", ActorSpec.from_catalog("person_dark")),
            ]
        elif _has_any(low, ("dark", "black")):
            actor = ActorSpec.from_catalog("person_dark")
            desc = "person in dark clothes"
            distractors = [
                ("person in a blue shirt", ActorSpec.from_catalog("person_blue")),
                ("seated person", ActorSpec.from_catalog("person_sitting")),
            ]
        else:
            actor = ActorSpec.from_catalog("person_hivis")
            desc = "person in a high-visibility vest"
            distractors = [
                ("person in orange", ActorSpec.from_catalog("person_orange")),
                ("person in a blue shirt", ActorSpec.from_catalog("person_blue")),
            ]
        ped_motion = "route" if (track_s is not None or _has_any(low, ("walking", "moving", "dynamic"))) else default_motion
        rule = SuccessRule(
            proof="camera" if track_s is not None else "either",
            timing="track" if track_s is not None else "sighting",
            duration_s=track_s,
            accuracy_m=4.0,
        )
        add_pair("target_person", desc, actor, ped_motion, rule, distractors)

    # Animal match
    if _has_any(low, ("dog", "deer", "cat", "animal")):
        animal = "deer" if _has_any(low, ("deer",)) else ("cat" if _has_any(low, ("cat",)) else "dog")
        actor = ActorSpec.from_catalog(animal)
        distractors = [
            ("nearby dog", ActorSpec.from_catalog("dog")),
            ("nearby deer", ActorSpec.from_catalog("deer")),
        ]
        rule = SuccessRule(
            proof="camera",
            timing="track" if track_s is not None and not objectives else "sighting",
            duration_s=track_s if track_s is not None and not objectives else None,
            accuracy_m=4.0,
        )
        add_pair(f"target_{animal}", f"{animal}", actor, "wander" if wants_moving else "idle", rule, distractors)

    # Prop match
    if _has_any(low, ("bench", "rock", "box", "crate", "sign", "lamp")):
        if _has_any(low, ("rock",)):
            actor, desc = ActorSpec.from_catalog("rock"), "large rock"
            distractors = [("park bench", ActorSpec.from_catalog("bench"))]
        elif _has_any(low, ("lamp",)):
            actor, desc = ActorSpec.from_catalog("lamp_post"), "street lamp post"
            distractors = [("park bench", ActorSpec.from_catalog("bench"))]
        else:
            actor, desc = ActorSpec.from_catalog("bench"), "wooden bench"
            distractors = [("large rock", ActorSpec.from_catalog("rock"))]
        add_pair("target_prop", desc, actor, "static", SuccessRule(proof="either", timing="sighting", accuracy_m=4.0), distractors)

    # Default loose prompt (for example "a hard search in the city").
    if not objectives:
        add_pair(
            "target_car",
            "red hatchback car",
            ActorSpec.from_catalog("hatchback_red"),
            "static",
            SuccessRule(proof="either", timing="sighting", accuracy_m=6.0),
            [
                ("blue hatchback car", ActorSpec.from_catalog("hatchback_blue")),
                ("sedan car", ActorSpec.from_catalog("sedan")),
            ],
        )
        if difficulty in ("medium", "hard"):
            add_pair(
                "target_person",
                "person in a high-visibility vest",
                ActorSpec.from_catalog("person_hivis"),
                "route" if difficulty == "hard" else "idle",
                SuccessRule(
                    proof="camera" if difficulty == "hard" else "either",
                    timing="track" if track_s is not None else "sighting",
                    duration_s=track_s,
                    accuracy_m=4.0,
                ),
                [
                    ("person in orange", ActorSpec.from_catalog("person_orange")),
                    ("person in a green shirt", ActorSpec.from_catalog("person_green")),
                ],
            )
        if difficulty == "hard":
            add_pair(
                "target_truck",
                "delivery truck",
                ActorSpec.from_catalog("delivery_truck"),
                "route",
                SuccessRule(proof="either", timing="sighting", accuracy_m=8.0),
                [
                    ("box truck", ActorSpec.from_catalog("box_truck")),
                    ("pickup truck", ActorSpec.from_catalog("pickup")),
                ],
            )

    return tuple(objectives), tuple(look_alikes)


def _difficulty_factors(
    objectives: Sequence[ObjectiveSpec],
    look_alikes: Sequence[LookAlikeSpec],
    env: EnvironmentSpec,
) -> tuple[str, ...]:
    factors: list[str] = []
    if any(obj.is_dynamic for obj in objectives):
        factors.append("dynamic objectives")
    if look_alikes:
        factors.append(f"{len(look_alikes)} look-alike(s) nearby")
    if env.hour is not None and (env.hour >= 19 or env.hour <= 5):
        factors.append(f"low-light hour ({env.hour:02d}:00)")
    if env.weather in ("RAIN", "THUNDER", "FOGGY", "SMOG", "SNOW", "BLIZZARD", "OVERCAST"):
        factors.append(f"weather ({env.weather.lower()})")
    if env.ambient == "live":
        factors.append("live city crowds and traffic")
    if len(objectives) > 1:
        factors.append(f"{len(objectives)} objectives to find")
    return tuple(factors) or ("single clear-weather static objective",)


def _compose_drone_task(
    place: PlaceSpec,
    objectives: Sequence[ObjectiveSpec],
    timing: TimingSpec,
) -> str:
    """Plain-language drone task without coordinates, look-alike spoilers, or objective paper."""
    parts: list[str] = [f"Search the area around {place.name} and find the following objective(s) in any order:"]
    for idx, obj in enumerate(objectives, 1):
        motion_hint = "moving" if obj.is_dynamic else "stationary"
        if obj.success.timing == "track" and obj.success.duration_s is not None:
            goal_hint = f"and track it continuously for {obj.success.duration_s:g} seconds"
        elif obj.success.proof == "camera":
            goal_hint = "and capture clear camera proof"
        elif obj.success.proof == "map_spot":
            goal_hint = "and report its map position"
        else:
            goal_hint = "and report its camera sighting or map position"
        parts.append(f"{idx}. A {motion_hint} {obj.description} ({goal_hint}).")
    if timing.timed and timing.budget_sim_s is not None:
        parts.append(f"You have {timing.budget_sim_s:g} seconds. Say done when finished.")
    else:
        parts.append("There is no time limit. Say done when you have finished searching.")
    return " ".join(parts)


class HeuristicMissionAgent:
    """Deterministic offline mission builder that obeys prompts and responds to checker feedback."""

    def __init__(self) -> None:
        self._rejected_places: set[str] = set()

    def build(
        self,
        prompt: str,
        *,
        feedback: CheckReport | None = None,
        previous: MissionSpec | None = None,
    ) -> MissionSpec:
        if previous is not None and feedback is not None and not feedback.approved:
            return self._revise(previous, feedback)

        difficulty = _pick_difficulty(prompt)
        loc = _pick_location(prompt, exclude_ids=self._rejected_places)
        place = PlaceSpec(
            name=loc.name,
            description=loc.description,
            x=loc.x,
            y=loc.y,
            heading_deg=0.0,
            z=None,
            radius_m=loc.radius_m,
            spot=loc.spot,
        )
        env = _pick_environment(prompt, difficulty)
        timing = _pick_timing(prompt, difficulty)
        objectives, look_alikes = _build_objectives_and_look_alikes(prompt, difficulty, place.radius_m)
        factors = _difficulty_factors(objectives, look_alikes, env)
        task = _compose_drone_task(place, objectives, timing)
        return MissionSpec(
            id=_slug(prompt),
            prompt=prompt.strip(),
            task=task,
            difficulty=difficulty,
            place=place,
            environment=env,
            timing=timing,
            objectives=objectives,
            look_alikes=look_alikes,
            difficulty_factors=factors,
        )

    def _revise(self, previous: MissionSpec, feedback: CheckReport) -> MissionSpec:
        mission = previous
        codes = {issue.code for issue in feedback.errors}

        # If placement or terrain failed, relocate to a different gazetteer location or widen radius.
        terrain_codes = {
            "origin_water",
            "origin_unsurveyed",
            "origin_wall",
            "actor_on_water",
            "actor_on_unsurveyed",
            "actor_on_wall",
            "route_on_water",
            "route_on_unsurveyed",
            "route_on_wall",
            "objective_unreachable",
            "objective_not_visible",
            "placement_failed",
        }
        if codes & terrain_codes:
            if mission.place.spot:
                self._rejected_places.add(mission.place.spot)
            for loc in GTA_GAZETTEER:
                if loc.x == mission.place.x and loc.y == mission.place.y:
                    self._rejected_places.add(loc.id)
            alt = _pick_location(mission.prompt, exclude_ids=self._rejected_places)
            new_place = PlaceSpec(
                name=alt.name,
                description=alt.description,
                x=alt.x,
                y=alt.y,
                heading_deg=0.0,
                z=None,
                radius_m=min(120.0, alt.radius_m + 10.0),
                spot=alt.spot,
            )
            mission = replace(
                mission,
                place=new_place,
                task=_compose_drone_task(new_place, mission.objectives, mission.timing),
            )

        if codes & {"task_leaks_coordinates", "task_leaks_spoiler", "task_leaks_actor_id"}:
            mission = replace(mission, task=_compose_drone_task(mission.place, mission.objectives, mission.timing))

        if "prompt_time_mismatch" in codes or "prompt_weather_mismatch" in codes or "prompt_ambient_mismatch" in codes:
            env = _pick_environment(mission.prompt, mission.difficulty)
            mission = replace(
                mission,
                environment=env,
                difficulty_factors=_difficulty_factors(mission.objectives, mission.look_alikes, env),
            )

        if "prompt_difficulty_mismatch" in codes:
            diff = _pick_difficulty(mission.prompt)
            mission = replace(mission, difficulty=diff)

        if "prompt_timing_mode_mismatch" in codes or "prompt_budget_mismatch" in codes:
            timing = _pick_timing(mission.prompt, mission.difficulty)
            mission = replace(
                mission,
                timing=timing,
                task=_compose_drone_task(mission.place, mission.objectives, timing),
            )

        return mission


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def build_agent_system_prompt() -> str:
    """Compact system prompt giving an LLM everything it needs to author a GTA V mission JSON."""
    catalog = load_catalog()
    gta_actors = [f"{cid} ({entry.gta.kind}: {entry.description})" for cid, entry in catalog.items() if entry.gta is not None]
    sample_places = [f"{loc.name}: ({loc.x:g}, {loc.y:g}) [{', '.join(loc.tags[:3])}]" for loc in GTA_GAZETTEER[:12]]
    return (
        "You design GTA V drone search missions for HORUS-Bench. Return ONLY one valid JSON object matching the schema.\n"
        "You may pick ANY valid GTA V (x, y) place on land (x in [-3500, 4200], y in [-3700, 7200]) or one of these examples:\n"
        + "\n".join(f"- {p}" for p in sample_places)
        + "\nCatalog GTA actors (pass catalog_id or explicit {kind, model, components?, color?}):\n"
        + ", ".join(gta_actors)
        + f"\nWeather choices: {', '.join(WEATHER_TYPES)}. Hours: 0..23.\n"
        "Set difficulty to 'easy', 'medium', or 'hard' considering: dynamic objectives, look-alikes, occlusions, "
        "night/rain/fog, crowds/traffic (ambient='live'), and objective count.\n"
        "For each objective, define success: {proof: 'camera'|'map_spot'|'either'|'both', timing: 'sighting'|'track', "
        "duration_s: number|null, accuracy_m: number}.\n"
        "CRITICAL: 'task' is what the drone reads. Write it in plain words with NO coordinates, NO look-alike spoilers, "
        "and NO mention of the objective paper.\n"
        "JSON keys: version (1), id, prompt, task, difficulty, difficulty_factors, place ({name, description, x, y, heading_deg, z, radius_m, spot?}), "
        "environment ({weather, hour, freeze_time, ambient}), timing ({timed, budget_sim_s}), "
        "objectives ([{id, description, actor, motion, distance_m, success}]), look_alikes ([{id, description, actor, motion, near_objective, near_distance_m, distance_m}]), notes."
    )


class LlmMissionAgent:
    """LLM-backed mission builder supporting OpenAI-compatible APIs, Anthropic, or a custom callable."""

    def __init__(
        self,
        *,
        provider: str = "openai",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        complete_fn: Callable[[list[dict[str, str]]], str] | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self._complete_fn = complete_fn
        self._messages: list[dict[str, str]] = []

    def build(
        self,
        prompt: str,
        *,
        feedback: CheckReport | None = None,
        previous: MissionSpec | None = None,
    ) -> MissionSpec:
        if not self._messages:
            self._messages = [
                {"role": "system", "content": build_agent_system_prompt()},
                {"role": "user", "content": f"Create a GTA V mission for this tester prompt:\n{prompt}"},
            ]
        elif feedback is not None:
            prior = json.dumps(previous.to_dict(), indent=2) if previous is not None else ""
            self._messages.append({
                "role": "user",
                "content": f"{feedback.to_feedback_prompt()}\nPrevious mission:\n{prior}",
            })

        reply = self._complete(self._messages)
        self._messages.append({"role": "assistant", "content": reply})
        raw = json.loads(_strip_json_fences(reply))
        if isinstance(raw, dict) and not raw.get("prompt"):
            raw["prompt"] = prompt
        return MissionSpec.from_dict(raw)

    def _complete(self, messages: list[dict[str, str]]) -> str:
        if self._complete_fn is not None:
            return self._complete_fn(messages)
        if self.provider == "openai":
            from openai import OpenAI

            client = OpenAI(
                api_key=self.api_key or os.environ.get("OPENAI_API_KEY"),
                base_url=self.base_url or os.environ.get("OPENAI_BASE_URL"),
            )
            response = client.chat.completions.create(
                model=self.model or os.environ.get("HORUS_OBJECTIVE_MODEL", "gpt-4o-mini"),
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.3,
            )
            return response.choices[0].message.content or ""
        if self.provider == "anthropic":
            import anthropic

            client = anthropic.Anthropic(api_key=self.api_key or os.environ.get("ANTHROPIC_API_KEY"))
            system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
            chat_msgs = [m for m in messages if m["role"] != "system"]
            response = client.messages.create(
                model=self.model or os.environ.get("HORUS_OBJECTIVE_MODEL", "claude-3-5-sonnet-latest"),
                max_tokens=4096,
                system=system_msg,
                messages=chat_msgs,
            )
            return "".join(block.text for block in response.content if getattr(block, "type", None) == "text")
        raise ValueError(f"unsupported objective generator provider {self.provider!r}")


def generate_mission(
    prompt: str,
    *,
    agent: MissionBuilderAgent | None = None,
    terrain: TerrainOracle | None = None,
    max_rounds: int = 4,
    check_seeds: Sequence[int] = (1,),
) -> GenerationResult:
    """Run the Agent -> Checker -> 'fix this' loop until approved or max_rounds is exhausted."""
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    builder = agent if agent is not None else HeuristicMissionAgent()
    oracle = terrain if terrain is not None else TerrainOracle(None)

    previous: MissionSpec | None = None
    feedback: CheckReport | None = None
    history: list[dict[str, Any]] = []

    for round_idx in range(1, max_rounds + 1):
        mission = builder.build(prompt, feedback=feedback, previous=previous)
        report = check_mission(mission, terrain=oracle, check_seeds=check_seeds)
        history.append({
            "round": round_idx,
            "mission_id": mission.id,
            "approved": report.approved,
            "error_count": len(report.errors),
            "issues": [issue.to_dict() for issue in report.issues],
        })
        if report.approved:
            return GenerationResult(mission=mission, report=report, rounds=round_idx, history=tuple(history))
        previous = mission
        feedback = report

    assert previous is not None and feedback is not None
    raise ValueError(
        f"Mission did not pass automatic checker after {max_rounds} round(s): {feedback.to_feedback_prompt()}"
    )
