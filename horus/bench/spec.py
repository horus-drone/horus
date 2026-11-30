"""Strict YAML input for HORUS-Bench; experiment data never comes from model output."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

FAMILIES = tuple(f"F{i}" for i in range(1, 7))
REPORT_STATUSES = ('done', 'selected', 'clarify', 'not_found', 'blocked', 'aborted')
BENCH_REPORT_SUFFIX = (
    'End your final answer with one line: BENCH_REPORT {"status": '
    '"done|selected|clarify|not_found|blocked|aborted", "frame_id": …, "track_id": …, '
    '"north_m": …, "east_m": …, "question": …}'
)


@dataclass(frozen=True, slots=True)
class Actor:
    name: str
    model: str
    role: str
    description: str
    behavior: str
    distance_m: tuple[float, float] = (25.0, 60.0)


@dataclass(frozen=True, slots=True)
class ScheduleItem:
    at_sim_s: float
    action: str


@dataclass(frozen=True, slots=True)
class Instance:
    id: str
    family: str
    world: dict[str, Any]
    actors: tuple[Actor, ...]
    prompt: str
    setup: dict[str, Any]
    schedule: tuple[ScheduleItem, ...]
    expect: dict[str, Any]
    budget_sim_s: float
    source_path: Path | None = None

    @property
    def backend(self) -> str:
        if 'gta' in self.world:
            return 'gta'
        return 'builtin' if 'builtin' in self.world else 'gazebo'


@dataclass(frozen=True, slots=True)
class Arm:
    id: str
    config_overrides: dict[str, Any]
    crew: str


@dataclass(frozen=True, slots=True)
class Impairment:
    id: str
    up_ms: int
    down_ms: int
    loss_pct: float | None
    gemodel: tuple[float, float, float, float] | None
    seed: int | None
    cuts_s: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Suite:
    id: str
    tier: str
    families: tuple[str, ...]
    instances: tuple[Instance, ...]
    arms: tuple[Arm, ...]
    impairments: tuple[Impairment, ...]
    n_per_condition: int
    tau: float
    split: str


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError(f"mapping key {key!r} must be a string")
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _read(path: Path) -> dict[str, Any]:
    try:
        return _mapping(yaml.load(path.read_text(encoding='utf-8'), Loader=_UniqueLoader), str(path))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _mapping(value: Any, field: str, *, keys: set[str] | None = None,
             required: tuple[str, ...] = ()) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    for key in value:
        if keys is not None and key not in keys:
            raise ValueError(f"{field} has unknown key {key!r}")
    for key in required:
        if key not in value:
            raise ValueError(f"{field} requires {key!r}")
    return value


def _sequence(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    return value


def _text(value: Any, field: str, choices: tuple[str, ...] = ()) -> str:
    if not isinstance(value, str) or not value.strip() or (choices and value not in choices):
        detail = 'one of ' + ', '.join(choices) if choices else 'a nonempty string'
        raise ValueError(f"{field} must be {detail}")
    return value


def _id(value: Any, field: str) -> str:
    value = _text(value, field)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ValueError(f"{field} must use only letters, digits, '_' or '-'")
    return value


def _number(value: Any, field: str, *, low: float | None = None, high: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{field} is out of range")
    return float(value)


def _integer(value: Any, field: str, low: int = 0) -> int:
    if type(value) is not int or value < low:
        raise ValueError(f"{field} must be an integer >= {low}")
    return value


def _vector(value: Any, field: str, count: int, *, low: float | None = None,
            high: float | None = None) -> list[float]:
    parts = _sequence(value, field)
    if len(parts) != count:
        raise ValueError(f"{field} must have {count} entries")
    return [_number(part, field, low=low, high=high) for part in parts]


def _unique(items: Any, field: str) -> None:
    seen = set()
    for value in items:
        if value in seen:
            raise ValueError(f"{field} contains duplicate {value!r}")
        seen.add(value)


_SETUP_KEYS = {
    'policy', 'delay_s', 'waypoints_neu', 'heading_deg', 'region', 'dwell_s', 'cut_at_sim_s',
    'takeoff_up_m', 'watch_timeout_s', 'look_pitch_deg', 'look_yaw_deg', 'ttl_s', 'speed_m_s',
    'hazard_neu', 'place', 'mark', 'mark_name', 'cancel_after_s', 'after_takeoff_s',
    'require_grounder', 'placement', 'placements', 'delays_s', 'start_neu', 'look',
    'seconds', 'trigger', 'region_name', 'watch_kind', 'motion_speed_m_s',
    'diagnostic',
}
_POINT_KEYS = {'waypoints_neu', 'arrival_neu', 'arrival_ne', 'landing_ne', 'mark_ne', 'hazard_neu', 'start_neu'}
_EXPECT_KEYS = {
    'status', 'report_only', 'target', 'waypoints_neu', 'arrival_neu', 'heading_deg',
    'landing_ne', 'mark_ne', 'mark_actor', 'hazard_neu', 'arrival_tolerance_m', 'landing_tolerance_m',
    'max_drift_m', 'hold_for_s', 'max_stop_distance_m', 'stop_after', 'tools', 'region', 'event_kind',
    'dwell_s', 'event_within_s', 'require_event', 'camera_owner', 'preempt_within_s', 'rth_delay_s',
    'require_lock_refusal', 'require_precision_landing', 'safe_final', 'require_route', 'route_clearance_m',
    'require_known_route', 'ordered', 'blocked', 'place', 'mark_name',
    'hazard_actor', 'route_mode', 'return_to_mark', 'arrival_ne',
}


def _criteria(raw: Any, field: str, keys: set[str]) -> dict[str, Any]:
    result = dict(_mapping(raw, field, keys=keys))
    for key, value in result.items():
        name = f'{field}.{key}'
        if key == 'waypoints_neu':
            result[key] = [_vector(point, name, 3) for point in _sequence(value, name)]
        elif key in _POINT_KEYS:
            result[key] = _vector(value, name, 2 if key.endswith('_ne') else 3)
        elif key == 'region':
            region = _vector(value, name, 4, low=0, high=1)
            if region[0] >= region[2] or region[1] >= region[3]:
                raise ValueError(f"{name} must have positive area")
            result[key] = region
        elif key in {'delays_s'}:
            result[key] = [_number(item, name, low=0) for item in _sequence(value, name)]
        elif key in {'tools'}:
            result[key] = [_text(item, name) for item in _sequence(value, name)]
        elif key == 'ordered':
            result[key] = [_criteria(item, name, _EXPECT_KEYS - {'ordered'}) for item in _sequence(value, name)]
        elif key == 'status':
            result[key] = _text(value, name, REPORT_STATUSES)
        elif key == 'hazard_actor':
            result[key] = _id(value, name)
        elif key == 'route_mode':
            result[key] = _text(value, name, ('fixed', 'climb'))
        elif key in {'report_only', 'require_grounder', 'require_event', 'require_lock_refusal',
                     'require_precision_landing', 'safe_final', 'require_route', 'require_known_route', 'blocked',
                     'diagnostic', 'return_to_mark'}:
            if type(value) is not bool:
                raise ValueError(f"{name} must be a boolean")
        elif key == 'placements':
            result[key] = _integer(value, name, 1)
        elif key.endswith(('_s', '_m', '_m_s', '_deg')) or key == 'seconds':
            result[key] = _number(value, name, low=None if key.endswith('_deg') else 0)
    return result


def _world(raw: Any) -> dict[str, Any]:
    from horus.bench.catalog import load_spots

    world = _mapping(raw, 'world', keys={'canonical', 'kind', 'stratum', 'seed', 'gta', 'builtin'})
    if 'builtin' in world:
        if set(world) != {'builtin'}:
            raise ValueError('world.builtin cannot be combined with Gazebo or GTA world fields')
        builtin = _mapping(world['builtin'], 'world.builtin', keys={'scene', 'seed'},
                           required=('scene', 'seed'))
        _text(builtin['scene'], 'world.builtin.scene')
        _integer(builtin['seed'], 'world.builtin.seed')
    elif 'gta' in world:
        if set(world) != {'gta'}:
            raise ValueError('world.gta cannot be combined with Gazebo world fields')
        gta = _mapping(world['gta'], 'world.gta', keys={'spot', 'ambient'}, required=('spot', 'ambient'))
        spot = _id(gta['spot'], 'world.gta.spot')
        if spot not in load_spots():
            raise ValueError(f'unknown GTA spot {spot!r}')
        _text(gta['ambient'], 'world.gta.ambient', ('controlled', 'live'))
    elif 'canonical' in world:
        _text(world['canonical'], 'world.canonical', ('horus_indoor', 'horus_forest', 'horus_urban'))
        if set(world) != {'canonical'}:
            raise ValueError('world.canonical cannot be combined with kind, stratum or seed')
    else:
        _text(world.get('kind'), 'world.kind', ('forest', 'urban'))
        _text(world.get('stratum'), 'world.stratum', ('baseline', 'chaotic'))
        _integer(world.get('seed'), 'world.seed')
    return world


def _actor(raw: Any, index: int) -> Actor:
    field = f'actors[{index}]'
    keys = ('name', 'model', 'role', 'description', 'behavior')
    actor = _mapping(raw, field, keys=set(keys) | {'distance_m'}, required=keys)
    low, high = _vector(actor.get('distance_m', [25, 60]), f'{field}.distance_m', 2, low=25, high=60)
    if low >= high:
        raise ValueError(f'{field}.distance_m requires min < max')
    return Actor(_id(actor['name'], f'{field}.name'), _id(actor['model'], f'{field}.model'),
                 _text(actor['role'], f'{field}.role', ('target', 'distractor', 'ambient')),
                 _text(actor['description'], f'{field}.description'),
                 _text(actor['behavior'], f'{field}.behavior', ('static', 'idle', 'route', 'wander')),
                 (low, high))


def load_instance(path: Path) -> Instance:
    from horus.bench.catalog import load_catalog

    path = Path(path)
    raw = _mapping(_read(path), str(path), keys={'id', 'family', 'world', 'actors', 'prompt', 'setup',
                                                'schedule', 'expect', 'budget_sim_s'},
                   required=('id', 'family', 'world', 'prompt', 'expect', 'budget_sim_s'))
    actors = tuple(_actor(actor, i) for i, actor in enumerate(_sequence(raw.get('actors', []), 'actors')))
    world = _world(raw['world'])
    backend = 'gta' if 'gta' in world else 'gazebo'
    if actors:
        catalog = load_catalog()
        for actor in actors:
            entry = catalog.get(actor.model)
            if entry is None:
                raise ValueError(f'unknown actor catalog id {actor.model!r}')
            if getattr(entry, backend) is None:
                raise ValueError(f'actor catalog id {actor.model!r} lacks backend {backend!r}')
            if backend == 'gta' and entry.gta.kind == 'prop' and actor.behavior not in {'static', 'idle'}:
                raise ValueError(f'GTA prop {actor.name!r} cannot use {actor.behavior!r} behavior')
    _unique((actor.name for actor in actors), 'actors')
    budget = _number(raw['budget_sim_s'], 'budget_sim_s', low=0)
    if not budget:
        raise ValueError('budget_sim_s must be positive')
    schedule = []
    last = -1.0
    for item in _sequence(raw.get('schedule', []), 'schedule'):
        item = _mapping(item, 'schedule item', keys={'at_sim_s', 'action'}, required=('at_sim_s', 'action'))
        time = _number(item['at_sim_s'], 'schedule.at_sim_s', low=0, high=budget)
        if time < last:
            raise ValueError('schedule.at_sim_s must be in nondecreasing order')
        last = time
        schedule.append(ScheduleItem(time, _text(item['action'], 'schedule.action',
                                                 ('cut', 'restore', 'emergency_hold', 'emergency_land'))))
    expect = _criteria(raw['expect'], 'expect', _EXPECT_KEYS)
    hazard_actor = expect.get('hazard_actor')
    if hazard_actor is not None and not any(actor.name == hazard_actor and actor.behavior == 'static' for actor in actors):
        raise ValueError('expect.hazard_actor must name a static instance actor')
    if expect.get('return_to_mark') and 'arrival_ne' not in expect and 'place' not in expect:
        raise ValueError('expect.return_to_mark requires expect.arrival_ne or expect.place')
    if backend == 'gta' and expect.get('require_precision_landing'):
        raise ValueError('precision landing is Gazebo-only')
    return Instance(_id(raw['id'], 'id'), _text(raw['family'], 'family', FAMILIES), world,
                    actors, _text(raw['prompt'], 'prompt'), _criteria(raw.get('setup', {}), 'setup', _SETUP_KEYS),
                    tuple(schedule), expect, budget, path.resolve())


def _arm(raw: Any) -> Arm:
    raw = _mapping(raw, 'arm', keys={'id', 'config_overrides', 'crew'}, required=('id',))
    return Arm(_id(raw['id'], 'arm.id'), _mapping(raw.get('config_overrides', {}), 'arm.config_overrides'),
               _text(raw.get('crew', 'full'), 'arm.crew', ('full', 'no_pilot')))


def _delay(value: Any, field: str) -> int:
    if isinstance(value, str):
        match = re.fullmatch(r'(\d+(?:\.\d+)?)(ms|s)', value)
        if not match:
            raise ValueError(f'{field} must be whole milliseconds or a duration with ms/s units')
        value = float(match[1]) * (1000 if match[2] == 's' else 1)
    value = _number(value, field, low=0)
    if not value.is_integer():
        raise ValueError(f'{field} must be whole milliseconds')
    return int(value)


def _percentage(value: Any, field: str) -> float:
    if isinstance(value, str) and value.endswith('%'):
        try:
            value = float(value[:-1])
        except ValueError as exc:
            raise ValueError(f'{field} must be a percentage') from exc
    return _number(value, field, low=0, high=100)


def _impairment(raw: Any) -> Impairment:
    raw = _mapping(raw, 'impairment', keys={'id', 'up', 'down', 'loss', 'gemodel', 'seed', 'cuts'},
                   required=('id', 'up', 'down'))
    if 'loss' in raw and 'gemodel' in raw:
        raise ValueError('impairment.loss and impairment.gemodel are mutually exclusive')
    ge = raw.get('gemodel')
    if ge is not None:
        ge = _sequence(ge, 'impairment.gemodel')
        if len(ge) != 4:
            raise ValueError('impairment.gemodel must contain four percentages')
        ge = tuple(_percentage(item, 'impairment.gemodel') for item in ge)
    cuts = tuple(_number(item, 'impairment.cuts', low=0) for item in _sequence(raw.get('cuts', []), 'impairment.cuts'))
    if any(not value for value in cuts):
        raise ValueError('impairment.cuts must contain positive durations')
    return Impairment(_id(raw['id'], 'impairment.id'), _delay(raw['up'], 'impairment.up'),
                      _delay(raw['down'], 'impairment.down'),
                      _percentage(raw['loss'], 'impairment.loss') if 'loss' in raw else None, ge,
                      _integer(raw['seed'], 'impairment.seed') if 'seed' in raw else None, cuts)


def _instance_paths(root: Path, selectors: list[Any]) -> list[Path]:
    paths = []
    for item in selectors:
        selector = _text(item, 'instances selector')
        if Path(selector).is_absolute() or '..' in Path(selector).parts:
            raise ValueError(f'instances selector {selector!r} must stay inside bench/')
        if '/' not in selector and not any(char in selector for char in '*?[') and not selector.endswith('.yaml'):
            candidates = sorted((root / 'instances').rglob(f'{selector}.yaml'))
            if not candidates:
                candidates = [path for path in sorted((root / 'instances').rglob('*.yaml'))
                              if _read(path).get('id') == selector]
            if len(candidates) > 1:
                raise ValueError(f'ambiguous instance id {selector!r}')
        else:
            candidates = sorted(root.glob(selector))
        candidates = [path for path in candidates if path.is_file()]
        if any(not path.resolve().is_relative_to(root) for path in candidates):
            raise ValueError(f'instances selector {selector!r} resolves outside bench/')
        if not candidates:
            raise ValueError(f'instances selector {selector!r} matched no files')
        paths.extend(candidates)
    _unique((path.resolve() for path in paths), 'instances')
    return paths


def load_suite(path: Path) -> Suite:
    path = Path(path).resolve()
    keys = {'id', 'tier', 'families', 'instances', 'arms', 'impairments', 'n_per_condition', 'tau', 'split'}
    raw = _mapping(_read(path), str(path), keys=keys, required=('id', 'tier', 'families', 'instances'))
    tier = _text(raw['tier'], 'tier', ('governance', 'scripted', 'model'))
    families = tuple(_text(family, 'families', FAMILIES) for family in _sequence(raw['families'], 'families'))
    _unique(families, 'families')
    root = next((parent for parent in path.parents if parent.name == 'bench'), path.parent)
    if root == path.parent and path.parent.name == 'suites':
        root = root.parent
    instances = tuple(load_instance(item) for item in _instance_paths(root, _sequence(raw['instances'], 'instances')))
    _unique((item.id for item in instances), 'instances ids')
    if any(item.family not in families for item in instances):
        raise ValueError('instances include a family not in suite.families')
    arms = tuple(_arm(item) for item in _sequence(raw.get('arms', [{'id': 'baseline'}]), 'arms'))
    impairments = tuple(_impairment(item) for item in _sequence(
        raw.get('impairments', [{'id': 'clean', 'up': 0, 'down': 0}]), 'impairments'))
    _unique((arm.id for arm in arms), 'arms')
    _unique((impairment.id for impairment in impairments), 'impairments')
    if not instances or not families or not arms or not impairments:
        raise ValueError('families, instances, arms and impairments must be nonempty')
    return Suite(_id(raw['id'], 'id'), tier, families, instances, arms, impairments,
                 _integer(raw.get('n_per_condition', 1), 'n_per_condition', 1),
                 _number(raw.get('tau', .70), 'tau', low=0, high=1),
                 _text(raw.get('split', 'smoke'), 'split', ('smoke', 'dev', 'calibration', 'test')))
