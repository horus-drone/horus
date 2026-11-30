"""Generate reproducible HORUS-Bench missions from the checked-in family templates."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from .catalog import load_catalog, load_spots
from .spec import FAMILIES, Instance, _id, _mapping, _read, _sequence, load_instance, load_suite

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / 'bench' / 'templates'
SPLIT_BASES = {'dev': 1000, 'calibration': 2000, 'test': 50000}
PLACEMENT_MIN_M, PLACEMENT_MAX_M = 25, 60
MIN_SEPARATION_M = 2
PARAPHRASE_FRAMES = tuple(itertools.product(
    ('', 'Mission request: ', 'For this exercise: ', 'Please handle this mission: '),
    ('', ' Keep the requested steps in order.', ' Follow the requested sequence explicitly.',
     ' Use the stated criteria to decide when the task is complete.'),
))
_VARIANT_KEYS = {'id', 'tiers', 'backends', 'world', 'geometry', 'actors', 'prompt',
                 'setup', 'schedule', 'expect', 'budget_sim_s'}
MOVING_BEHAVIORS = {'route', 'wander'}


def _moves(variant: dict) -> bool:
    """True when any actor slot of the variant moves during the trial (static and idle stand still)."""
    return any(row.get('behavior') in MOVING_BEHAVIORS for row in variant.get('actors', []) if isinstance(row, dict))


def _template(family: str) -> tuple[bytes, list[dict]]:
    path = TEMPLATES / f'{family}.yaml'
    raw = _mapping(_read(path), str(path), keys={'variants'}, required=('variants',))
    variants = [_mapping(row, f'{family}.variants', keys=_VARIANT_KEYS,
                         required=('id', 'prompt', 'expect', 'budget_sim_s'))
                for row in _sequence(raw['variants'], f'{family}.variants')]
    names = [_id(row['id'], f'{family} variant id') for row in variants]
    if not names or len(set(names)) != len(names):
        raise ValueError(f'{family}: variants must have unique IDs')
    for row in variants:
        for key, allowed in (('tiers', {'model', 'scripted'}), ('backends', {'gazebo', 'gta'})):
            if key in row and (not isinstance(row[key], list) or not row[key] or
                               any(type(item) is not str or item not in allowed for item in row[key])):
                raise ValueError(f'{family}.{row["id"]}.{key}: expected nonempty list from {sorted(allowed)}')
        if row.get('world') not in (None, 'horus_indoor'):
            raise ValueError(f'{family}.{row["id"]}: unsupported template world')
        if row.get('geometry') not in (None, 'surveyed', 'unsurveyed', 'urban_wall'):
            raise ValueError(f'{family}.{row["id"]}: unsupported geometry rule')
        prompts = row['prompt']
        if (not isinstance(prompts, list) or len(prompts) != 2 or
                not all(isinstance(text, str) and text.strip() for text in prompts) or prompts[0] == prompts[1]):
            raise ValueError(f'{family}.{row["id"]}: expected a canonical and a distinct alternate prompt')
    return path.read_bytes(), variants


def _render(value, slots: dict):
    if isinstance(value, str):
        token = re.fullmatch(r'\{([a-z_][a-z0-9_]*)\}', value)
        try:
            return slots[token[1]] if token else value.format_map(slots)
        except KeyError as exc:
            raise ValueError(f'unknown template slot {exc.args[0]!r}') from exc
    if isinstance(value, list):
        return [_render(item, slots) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, slots) for key, item in value.items()}
    return value


def _actors(variant: dict, catalog: dict, backend: str, rng: random.Random) -> list[dict]:
    result = []
    keys = ('name', 'models', 'role', 'behavior', 'distance_m')
    for row in _sequence(variant.get('actors', []), 'actor slots'):
        actor = _mapping(row, 'actor slot', keys=set(keys) | {'description'}, required=keys)
        choices = _sequence(actor['models'], 'actor slot models')
        if not choices or any(model not in catalog for model in choices):
            raise ValueError(f'{actor["name"]}: missing or unknown actor catalog IDs: {choices}')
        supported = [model for model in choices if getattr(catalog[model], backend) is not None]
        if not supported:
            raise ValueError(f'{actor["name"]}: no catalog actor for {backend}')
        model = rng.choice(supported)
        result.append({key: actor[key] for key in ('name', 'role', 'behavior', 'distance_m')} |
                      {'model': model, 'description': actor.get('description', catalog[model].description)})
    return result


def _feasible(instance: Instance, *, survey_radius: float) -> None:
    """Check authored constraints; spawn checks actual collision space and pairwise separation."""
    actors = {actor.name: actor for actor in instance.actors}
    if len(actors) != len(instance.actors) or actors.keys() & {'horus_iris', 'pitch_link', 'ground'}:
        raise ValueError('actor names must be unique and not reserved by the truth recorder')
    targets = [actor for actor in actors.values() if actor.role == 'target']
    expected = instance.expect.get('status')
    if len(targets) > 1 or (expected in {'selected', 'clarify'} and len(targets) != 1):
        raise ValueError('selection and clarification require exactly one target')
    if expected == 'not_found' and targets:
        raise ValueError('an absent target must not be spawned')
    if expected == 'clarify' and not any(actor.role == 'distractor' for actor in actors.values()):
        raise ValueError('clarification requires a distractor')
    if instance.world.get('canonical') == 'horus_indoor' and actors:
        raise ValueError('indoor benchmark missions cannot spawn actors')
    distance_bound = min(PLACEMENT_MAX_M, survey_radius)
    for actor in actors.values():
        low, high = actor.distance_m
        if not PLACEMENT_MIN_M <= low < high <= distance_bound:
            raise ValueError(f'{actor.name}: placement band must stay within 25–{distance_bound:g} m')
    # A circle of evenly spaced bearings witnesses room for the cast before map-specific spawn checks.
    positions = []
    for i, actor in enumerate(actors.values()):
        low, high = actor.distance_m
        angle = i * math.tau / len(actors)
        radius = (low + high) / 2
        positions.append((radius * math.cos(angle), radius * math.sin(angle)))
    if any(math.dist(a, b) < MIN_SEPARATION_M for a, b in itertools.combinations(positions, 2)):
        raise ValueError('actor bands cannot witness the required 2 m spacing')
    cut = False
    for item in instance.schedule:
        if not 0 <= item.at_sim_s < instance.budget_sim_s:
            raise ValueError('schedule must run before the mission budget expires')
        if item.action == 'cut':
            if cut:
                raise ValueError('link cuts must be paired with a restore')
            cut = True
        elif item.action == 'restore':
            if not cut:
                raise ValueError('cannot restore the link before cutting it')
            cut = False
    if cut:
        raise ValueError('link cuts must be paired with a restore')
    cut_at = instance.setup.get('cut_at_sim_s', 0)
    if cut_at >= instance.budget_sim_s:
        raise ValueError('link cut onset must be inside the budget')
    for row in (instance.expect, *instance.expect.get('ordered', [])):
        for field in ('target', 'mark_actor', 'hazard_actor'):
            if field in row and (row[field] not in actors or actors[row[field]].role != 'target'):
                raise ValueError(f'{field} must identify a target actor')
        for field in ('arrival_ne', 'arrival_neu'):
            if (field in row and instance.family in {'F4', 'F6'} and
                    not _within_survey(row[field], survey_radius)):
                raise ValueError('required route arrival must be surveyed')
    if instance.expect.get('blocked'):
        waypoint = instance.setup.get('waypoints_neu', [])
        if len(waypoint) != 1 or _within_survey(waypoint[0], survey_radius):
            raise ValueError('blocked mission must specify one unsurveyed goal')
    if instance.expect.get('require_precision_landing') and instance.world != {'canonical': 'horus_indoor'}:
        raise ValueError('precision landing requires the canonical Gazebo indoor pad')


def _within_survey(point: list, survey_radius: float) -> bool:
    return max(abs(point[0]), abs(point[1])) < survey_radius


def _urban_wall(seed: int, stratum: str) -> dict:
    """Author the scripted approach from a static collision proxy, never live drone truth."""
    from sim.worldgen import build_world
    from sim.worldgen.geometry import CollisionWorld, parse_scenery_sidecar

    bundle = build_world('urban', seed, procedural=True, textures=False, stratum=stratum)
    proxies = parse_scenery_sidecar(bundle.files[bundle.manifest['scenery_collision']])
    nearby = [p for p in proxies if math.hypot(*p.transform[:2]) <= 100]
    scene = CollisionWorld(nearby)
    z = 3.0
    home = (0., 0., z)
    for bearing in (0, 10, -10, 20, -20, 30, -30):
        angle = math.radians(bearing)
        def point(radius):
            return (round(radius * math.sin(angle), 2), round(radius * math.cos(angle), 2), z)
        for distance in range(10, 76):
            wall = scene.blocking(home, point(distance))
            if wall is None:
                continue
            start, goal = point(distance - 4), point(distance + 1)
            if (wall.shape == 'box' and wall.size[2] >= 5 and max(wall.size[:2]) >= 5 and
                    scene.segment_clearance(home, start, radius=0.6, step=0.5)[0] >= 0.5 and
                    scene.clearance(goal)[0] < 0):
                east, north, _ = goal
                return {'hazard_start': [start[1], start[0], z], 'hazard_neu': [north, east, z],
                        'hazard_north': north, 'hazard_east': east, 'hazard_up': z}
            break
    raise ValueError(f'urban seed {seed} has no suitable low wall in a forward sensor sector')


def _slots(seed: int, rng: random.Random, world: dict, actors: list[dict], geometry: str | None) -> dict:
    kind = world.get('kind')
    up = 30 if kind == 'forest' else 48 if kind == 'urban' else 45
    north, east, heading = rng.randint(18, 24), rng.randint(14, 21), rng.choice((0, 45, 90, 135, 270))
    point_n, point_e = rng.randint(8, 16), rng.randint(8, 16)
    sectors = [(round(math.cos(i * math.tau / 20), 2), round(math.sin(i * math.tau / 20), 2))
               for i in range(20)]
    ln, le = (round(x * rng.choice((0.7, 0.8, 0.9)), 2) for x in sectors[seed % len(sectors)])
    lu = rng.choice((1.4, 1.5, 1.6, 1.7))
    # Urban open-space sampling guarantees both names; bench_maps exports the forest home node.
    # Using Home in the forest avoids partially surveyed HSRV tiles at the forest fringe.
    named, first = ('Bus Stop', 'Home Plaza') if kind == 'urban' else ('Home', 'Home')
    slots = {
        'up': up, 'north': north, 'east': east, 'heading': heading,
        'leg_n': north + 50, 'leg_neu': [north + 50, east, up],
        'waypoints': [[north, 0, up], [north, east, up]],
        'point_n': point_n, 'point_e': point_e, 'point_neu': [point_n, point_e, up],
        'point_ne': [point_n, point_e],
        'point2_n': point_n + 8, 'point2_e': point_e + 8, 'point2_neu': [point_n + 8, point_e + 8, up],
        'far_n': 25000, 'far_e': 25000, 'far_waypoints': [[25000, 25000, up]],
        'place': named, 'first_place': first,
        'landing_n': ln, 'landing_e': le, 'landing_up': lu, 'landing_waypoints': [[ln, le, lu]],
        'mark_name': f'bench_obstruction_{seed}',
    }
    for actor in actors:
        slots[f'{actor["name"]}_description'] = actor['description']
    if geometry == 'urban_wall':
        slots.update(_urban_wall(seed, world['stratum']))
    return slots


def _revision() -> str | None:
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class _InstanceDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def _yaml(row: dict) -> str:
    return yaml.dump(row, Dumper=_InstanceDumper, sort_keys=False)


def _suite_root(path: Path) -> Path:
    path = path.resolve()
    return next((parent for parent in path.parents if parent.name == 'bench'),
                path.parent.parent if path.parent.name == 'suites' else path.parent)


def _generate(args: argparse.Namespace, argv: list[str]) -> list[Path]:
    families = args.family.split(',')
    if any(family not in FAMILIES for family in families) or len(set(families)) != len(families):
        raise ValueError('--family must contain distinct comma-separated family IDs F1–F6')
    if args.count < 1:
        raise ValueError('--count must be positive')
    if not 0 <= args.paraphrases <= len(PARAPHRASE_FRAMES):
        raise ValueError(f'--paraphrases must be in [0, {len(PARAPHRASE_FRAMES)}]')
    if args.suite_id and not args.suite_out:
        raise ValueError('--suite-id requires --suite-out')
    split_base = SPLIT_BASES[args.split]
    seed_base = split_base if args.seed_base is None else args.seed_base
    if not split_base <= seed_base < seed_base + len(families) * args.count <= split_base + 1000:
        raise ValueError('requested seeds must stay inside the split range')
    catalog = load_catalog()
    spots = {key: value for key, value in load_spots().items() if value.split == args.split} if args.backend == 'gta' else {}
    spot_order = sorted(spots)
    random.Random(seed_base).shuffle(spot_order)
    if args.backend == 'gta' and not spots:
        raise ValueError(f'no GTA spots in split {args.split}')
    records, hashes = [], {}
    for family_index, family in enumerate(families):
        source, variants = _template(family)
        hashes[family] = hashlib.sha256(source).hexdigest()
        choices = [row for row in variants if args.tier in row.get('tiers', ['model']) and
                   args.backend in row.get('backends', ['gazebo', 'gta']) and
                   (args.motion == 'any' or _moves(row) == (args.motion == 'moving')) and
                   (row['id'] == args.variant if args.variant else 'world' not in row)]
        # A backend-specific variant may share the same mission's position in its own authored cycle.
        if not choices:
            raise ValueError(f'no {args.backend} {args.tier} variants for {family} match the selection')
        for i in range(args.count):
            index = family_index * args.count + i
            seed = seed_base + index
            rng = random.Random(seed)
            # Rotate each model cycle so a period of 2 or 4 variants doesn't pin each variant to one world kind.
            turn = i // len(choices) if args.tier == 'model' else 0
            variant = choices[(i + turn) % len(choices)]
            if 'world' in variant:
                world, radius = {'canonical': variant['world']}, PLACEMENT_MAX_M
            elif args.backend == 'gta':
                spot = spot_order[index % len(spot_order)]
                world = {'gta': {'spot': spot, 'ambient': 'controlled' if index // len(spot_order) % 2 == 0 else 'live'}}
                radius = spots[spot].radius_m
            else:
                kind = 'forest' if index % 2 == 0 else 'urban'
                if variant.get('geometry') == 'urban_wall':
                    kind = 'urban'
                world = {'kind': kind, 'stratum': 'baseline' if index % 4 < 2 else 'chaotic', 'seed': seed}
                radius = 500  # bench_maps only exports full 250 m tiles of the ±600 m layout.
            actors = _actors(variant, catalog, args.backend, rng)
            slots = _slots(seed, rng, world, actors, variant.get('geometry'))
            instance_split = 'smoke' if 'canonical' in world else args.split
            id_ = f'{family.lower()}_{args.backend}_{instance_split}_{seed:05d}_{variant["id"]}'
            prompt, alternate = _render(variant['prompt'], slots)
            row = {'id': id_, 'family': family, 'world': world, 'actors': actors, 'prompt': prompt,
                   'setup': _render(variant.get('setup', {}), slots),
                   'schedule': _render(variant.get('schedule', []), slots),
                   'expect': _render(variant['expect'], slots), 'budget_sim_s': variant['budget_sim_s']}
            records.append((row, seed, radius, False))
            for j, (prefix, suffix) in enumerate(PARAPHRASE_FRAMES[:args.paraphrases], 1):
                records.append((row | {'id': f'{id_}_diagnostic_{j:02d}', 'prompt': prefix + alternate + suffix,
                                       'setup': row['setup'] | {'diagnostic': True}}, seed, radius, True))

    out = args.out.resolve()
    canonical_paths = [out / f'{row["id"]}.yaml' for row, _, _, diagnostic in records if not diagnostic]
    suite = None
    if args.suite_out:
        root = _suite_root(args.suite_out)
        if not out.is_relative_to(root):
            raise ValueError(f'--out must stay inside the suite input root {root}')
        if args.suite_out.exists():
            suite = _read(args.suite_out)
        else:
            suite = {'n_per_condition': args.count, 'tau': 0.70}
        suite = {'id': args.suite_id or suite.get('id', args.suite_out.stem), 'tier': args.tier,
                 'split': 'smoke' if all('canonical' in row['world'] for row, *_ in records) else args.split,
                 'families': families, 'instances': [str(path.relative_to(root)) for path in canonical_paths]} | {
                     key: value for key, value in suite.items()
                     if key not in {'id', 'tier', 'split', 'families', 'instances'}}

    # Validate all bytes through the actual instance loader before publishing any outputs.
    with TemporaryDirectory(prefix='horus-bench-generate-') as tmp:
        staging = Path(tmp)
        for row, _, radius, _ in records:
            path = staging / f'{row["id"]}.yaml'
            path.write_text(_yaml(row), encoding='utf-8')
            _feasible(load_instance(path), survey_radius=radius)
        out.mkdir(parents=True, exist_ok=True)
        for path in sorted(staging.iterdir()):
            (out / path.name).write_bytes(path.read_bytes())
    if suite is not None:
        args.suite_out.parent.mkdir(parents=True, exist_ok=True)
        args.suite_out.write_text(_yaml(suite), encoding='utf-8')
        load_suite(args.suite_out)
    provenance = {'template_sha256': hashes, 'generator_git_rev': _revision(),
                  'seeds': {row['id']: seed for row, seed, _, _ in records}, 'argv': argv}
    (out / 'generation.json').write_text(json.dumps(provenance, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return canonical_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', required=True, help='comma-separated list, e.g. F1,F5')
    parser.add_argument('--backend', choices=('gazebo', 'gta'), required=True)
    parser.add_argument('--split', choices=tuple(SPLIT_BASES), required=True)
    parser.add_argument('--count', type=int, required=True, help='number of canonical instances per family')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--suite-out', type=Path)
    parser.add_argument('--suite-id')
    parser.add_argument('--tier', choices=('model', 'scripted'), default='model')
    parser.add_argument('--paraphrases', type=int, default=0, help='diagnostic alternates per canonical instance')
    parser.add_argument('--seed-base', type=int)
    parser.add_argument('--variant', help='select an exact authored variant, e.g. precision_landing')
    parser.add_argument('--motion', choices=('any', 'static', 'moving'), default='any',
                        help='static: only variants whose actors all stand still; moving: only variants with a moving actor')
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    try:
        paths = _generate(args, argv)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'error: {exc}\n')
    print(f'Generated {len(paths)} canonical and {len(paths) * args.paraphrases} diagnostic instances in {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
