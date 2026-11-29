"""Strict version-matrix inputs, static capability checks and resumable Koko scripts."""

from __future__ import annotations

import ast
import itertools
import json
import os
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal

from horus.config import CommanderSettings

from . import spec
from .campaign_types import TrialRow, trial_dir

ROOT = Path(__file__).resolve().parents[2]
Backend = Literal['gazebo', 'gta']
BACKENDS = ('gazebo', 'gta')
FAMILY_TOOLS = {
    'F1': {'take_off', 'goto', 'move', 'turn', 'look', 'hold', 'land', 'cancel', 'wait_for_task'},
    'F2': {'get_frame', 'list_candidates', 'point', 'set_vocabulary', 'get_candidate_motion'},
    'F3': {'watch_region', 'list_region_watches', 'wait_for_event', 'remove_region_watch'},
    'F4': {'find_place', 'get_area_map', 'plan_route', 'mark_place', 'goto'},
    'F5': {'set_camera_owner', 'operator_emergency', 'rth', 'land'},
}
FAMILY_TOOLS['F6'] = set.union(*FAMILY_TOOLS.values())


@dataclass(frozen=True)
class Version:
    id: str
    git: str | None


@dataclass(frozen=True)
class Model:
    id: str
    commander: dict


@dataclass(frozen=True)
class Cell:
    version: Version
    model: Model
    config: spec.Arm
    world: Backend

    @property
    def id(self) -> str:
        return f'{self.version.id}.{self.model.id}.{self.config.id}.{self.world}'


@dataclass(frozen=True)
class Campaign:
    id: str
    suites: tuple[tuple[Path, spec.Suite], ...]
    cells: tuple[Cell, ...]
    compare: tuple[tuple[str, str], ...]
    repeats: int


def _items(raw: object, field: str) -> list:
    items = spec._sequence(raw, field)
    if not items:
        raise ValueError(f'{field} must be nonempty')
    return items


def _suite_path(owner: Path, value: object) -> Path:
    path = Path(spec._text(value, 'suites'))
    if not path.suffix:
        path = path.with_suffix('.yaml')
    if path.is_absolute():
        return path.resolve()
    candidates = (owner.parent / path, ROOT / path, owner.parent.parent / 'suites' / path)
    return next((p for p in candidates if p.is_file()), candidates[0]).resolve()


def _instances(suite: spec.Suite, backend: Backend):
    return (i for i in suite.instances if i.backend == backend)


def load_campaign(path: Path) -> Campaign:
    """Resolve suites and arms, rejecting ambiguous cell and condition definitions."""
    path = Path(path).resolve()
    keys = ('versions', 'models', 'configs', 'worlds', 'suites', 'matrix')
    raw = spec._mapping(spec._read(path), str(path), keys={*keys, 'compare', 'repeats'}, required=keys)
    versions = []
    for item in _items(raw['versions'], 'versions'):
        item = spec._mapping(item, 'version', keys={'id', 'git', 'worktree'}, required=('id',))
        version_id = spec._id(item['id'], 'version.id')
        if 'git' in item and 'worktree' not in item:
            rev = spec._text(item['git'], 'version.git')
            if rev.startswith('-') or any(c.isspace() or ord(c) < 32 for c in rev):
                raise ValueError('version.git must be a git revision, not an option')
        elif 'git' not in item and item.get('worktree') is True:
            rev = None
        else:
            raise ValueError('version must specify exactly one of git or worktree: true')
        versions.append(Version(version_id, rev))
    spec._unique((x.id for x in versions), 'versions')

    models = []
    commander_keys = {f.name for f in fields(CommanderSettings)}
    for item in _items(raw['models'], 'models'):
        item = spec._mapping(item, 'model', keys={'id', 'commander'}, required=('id', 'commander'))
        override = spec._mapping(item['commander'], 'model.commander', keys=commander_keys)
        CommanderSettings(**override)  # Validate settings without removing their distinction from profile defaults.
        models.append(Model(spec._id(item['id'], 'model.id'), override))
    spec._unique((x.id for x in models), 'models')

    suite_paths = [_suite_path(path, item) for item in _items(raw['suites'], 'suites')]
    spec._unique(suite_paths, 'suites')
    suites = tuple((p, spec.load_suite(p)) for p in suite_paths)
    spec._unique((s.id for _, s in suites), 'suite ids')
    if any(s.tier == 'governance' for _, s in suites):
        raise ValueError('use horus-bench governance for governance suites')
    if any(s.tau != suites[0][1].tau for _, s in suites):
        raise ValueError('campaign suites must agree on tau')

    configs = []
    for item in _items(raw['configs'], 'configs'):
        if isinstance(item, str):
            arms = [arm for _, suite in suites for arm in suite.arms if arm.id == item]
            if not arms:
                raise ValueError(f'config {item!r} does not name a suite arm')
            if any(arm != arms[0] for arm in arms):
                raise ValueError(f'config {item!r} resolves to differing suite arms; use an inline arm')
            configs.append(arms[0])
        else:
            configs.append(spec._arm(item))
    spec._unique((x.id for x in configs), 'configs')
    worlds = [spec._text(w, 'worlds', BACKENDS) for w in _items(raw['worlds'], 'worlds')]
    spec._unique(worlds, 'worlds')
    candidates = (Cell(*args) for args in itertools.product(versions, models, configs, worlds))
    all_cells = {c.id: c for c in candidates}
    if raw['matrix'] == 'full':
        cells = tuple(all_cells.values())
    else:
        selected = []
        axes = ('version', 'model', 'config', 'world')
        for item in _items(raw['matrix'], 'matrix'):
            if not isinstance(item, str):
                item = spec._mapping(item, 'matrix cell', keys=set(axes), required=axes)
                item = '.'.join(spec._id(item[k], f'matrix.{k}') for k in axes)
            if item not in all_cells:
                raise ValueError(f'unknown matrix cell {item!r}')
            selected.append(item)
        spec._unique(selected, 'matrix cells')
        cells = tuple(all_cells[item] for item in selected)
    active = {c.id for c in cells}
    for backend in {c.world for c in cells}:
        if not any(any(_instances(s, backend)) for _, s in suites):
            raise ValueError(f'no {backend} instances in campaign suites')

    pairs = []
    for item in spec._sequence(raw.get('compare', []), 'compare'):
        pair = tuple(spec._text(x, 'compare cell') for x in spec._sequence(item, 'compare pair'))
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= active:
            raise ValueError(f'compare pair must name two distinct matrix cells: {pair!r}')
        pairs.append(pair)
    spec._unique((frozenset(pair) for pair in pairs), 'compare pairs')
    return Campaign(spec._id(path.stem, 'campaign filename'), suites, cells, tuple(pairs),
                    spec._integer(raw.get('repeats', 1), 'repeats', 1))


def required_tools(campaign: Campaign, backend: Backend | None = None) -> set[str]:
    families = {i.family for _, suite in campaign.suites for i in suite.instances
                if backend is None or i.backend == backend}
    return {'get_state'}.union(*(FAMILY_TOOLS[family] for family in families))


def _syntax(path: Path) -> ast.Module:
    try:
        return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    except FileNotFoundError:
        return ast.Module(body=[], type_ignores=[])


def probe_version(tree: Path, tools: set[str] | None = None) -> list[str]:
    """Check a version without importing or executing its source."""
    config = _syntax(tree / 'horus/config.py')
    class_fields = {
        node.name: {decl.target.id for decl in node.body if isinstance(decl, ast.AnnAssign)
                    and isinstance(decl.target, ast.Name)}
        for node in config.body if isinstance(node, ast.ClassDef)
    }
    missing = [f'{section}.{name}' for section, cls, name in (
        ('server', 'ServerSettings', 'evidence_log'),
        ('commander', 'CommanderSettings', 'evidence_log'),
        ('perception', 'PerceptionSettings', 'point_compensation'),
    ) if name not in class_fields.get(cls, set())]
    if tools is None:
        tools = {'get_state'}.union(*FAMILY_TOOLS.values())
    functions = {node.name for path in (tree / 'horus/mcp_server').rglob('*.py')
                 for node in _syntax(path).body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return missing + [f'MCP tool {name}' for name in sorted(tools - functions)]


def probe_runtime(tree: Path, image: str) -> list[str]:
    """Check that the SUT board imports against the pinned simulator image dependencies."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.:/_@-]*', image):
        raise ValueError('invalid simulator image name')
    # Missing Docker or a missing image is an operational error, not evidence against the version.
    digest = subprocess.run(['docker', 'image', 'inspect', '--format', '{{.Id}}', image],
                            check=True, text=True, stdout=subprocess.PIPE).stdout.strip()
    result = subprocess.run([
        'docker', 'run', '--rm', '--network', 'none', '-v', f'{tree.resolve()}:/horus:ro',
        '-w', '/horus', '-e', 'PYTHONPATH=/horus', '--entrypoint', '/opt/horus-venv/bin/python', digest,
        '-c', 'from horus.mcp_server.server import main; assert callable(main)',
    ], capture_output=True, text=True)
    if result.returncode in (125, 126, 127):
        raise RuntimeError(result.stderr.strip() or 'could not run board import check')
    return [f'board import in {digest}: {result.stderr.strip()}'] if result.returncode else []


def _path_for_run(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def _script(path: Path, body: list[str]) -> None:
    path.write_text('#!/usr/bin/env bash\nset -Eeuo pipefail\n\n' + '\n'.join(body) + '\n', encoding='utf-8')
    path.chmod(0o755)


def _version_root() -> str:
    default = str(ROOT.parent / 'horus-bench-v') if ROOT == Path.home() / 'horus-bench' else '/home/sero/horus-bench-v'
    root = os.environ.get('HORUS_BENCH_VERSION_ROOT', default)
    if not re.fullmatch(r'/home/[A-Za-z0-9_.-]+/horus-bench-v', root) or Path(root).parts[2] in ('.', '..'):
        raise ValueError('HORUS_BENCH_VERSION_ROOT must be /home/<user>/horus-bench-v')
    return root


def _conditions(campaign: Campaign, backend: Backend) -> list[tuple[Path, spec.Instance, spec.Impairment]]:
    # An overlapping clean condition in core and envelope is one sample, not two.
    conditions = {}
    for path, suite in campaign.suites:
        for instance, impairment in itertools.product(_instances(suite, backend), suite.impairments):
            key = (instance.id, impairment.id)
            source = (path, instance, impairment, suite.tier)
            previous = conditions.setdefault(key, source)
            if previous[1:] != source[1:]:
                raise ValueError(f'conflicting condition {instance.id}/{impairment.id} in {backend} suites')
    return [(path, instance, impairment) for path, instance, impairment, _ in conditions.values()]


def plan(campaign_path: Path, out_dir: Path) -> Path:
    """Write a stable JSONL trial plan and shell scripts; return the plan path."""
    campaign_path = campaign_path.resolve()
    campaign = load_campaign(campaign_path)
    version_root = _version_root()
    blocks: dict[str, list[TrialRow]] = {}
    planned: dict[str, dict[str, dict[str, dict]]] = {}
    cell_meta: dict[str, dict] = {}
    for backend in BACKENDS:
        cells = [c for c in campaign.cells if c.world == backend]
        if not cells:
            continue
        conditions = _conditions(campaign, backend)
        by_family: dict[str, dict[str, dict]] = {}
        for _, instance, impairment in conditions:
            data = asdict(impairment)
            prior = by_family.setdefault(instance.family, {}).setdefault(impairment.id, data)
            if prior != data:
                raise ValueError(f'conflicting impairment {impairment.id} in {backend} {instance.family}')
        planned[backend] = by_family
        for cell in cells:
            block = f'{backend}-{cell.version.id}'
            cell_meta[cell.id] = {'block': block, 'backend': backend, 'families': sorted(by_family)}
            block_rows = blocks.setdefault(block, [])
            tree = f'{version_root}/{cell.version.id}'
            for index, ((suite_path, instance, impairment), repeat) in enumerate(
                    itertools.product(conditions, range(campaign.repeats)), 1):
                assert instance.source_path is not None
                block_rows.append(TrialRow(
                    campaign.id, cell.id, cell.version.id, tree, cell.model.commander, asdict(cell.config),
                    backend, _path_for_run(suite_path), _path_for_run(instance.source_path), asdict(impairment),
                    repeat, f'{index:05d}-{instance.id}-{impairment.id}-r{repeat}',
                ))

    manifest = {
        'suite': campaign.id, 'tau': campaign.suites[0][1].tau, 'repeats': campaign.repeats,
        'cells': cell_meta, 'conditions': planned, 'compare': campaign.compare,
    }
    encoded = ''.join(json.dumps(asdict(row), sort_keys=True, allow_nan=False) + '\n'
                      for block_rows in blocks.values() for row in block_rows)
    manifest_text = json.dumps(manifest, indent=2) + '\n'
    scripts = out_dir / 'scripts'
    plan_path = out_dir / 'plan.jsonl'
    campaign_json = out_dir / 'campaign.json'
    if plan_path.exists() and (plan_path.read_text(encoding='utf-8') != encoded or
                               (campaign_json.exists() and campaign_json.read_text(encoding='utf-8') != manifest_text)):
        raise ValueError(f'{out_dir} already contains a different campaign plan')
    scripts.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(encoded, encoding='utf-8')
    campaign_json.write_text(manifest_text, encoding='utf-8')

    index = 0
    for block, block_rows in blocks.items():
        tree = shlex.quote(block_rows[0].sut_tree or '')
        backend = block_rows[0].world_backend
        probe_args = f'--backend {backend} --record "$out/probes/{block}.json"'
        script = [
            'out="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"',
            f'tree={tree}',
            '[[ -d "$tree" ]] || { printf "Missing version tree: %s (run sync_versions.sh on the laptop)\\n" "$tree" >&2; exit 1; }',
            f'if horus-bench campaign probe {shlex.quote(_path_for_run(campaign_path))} --tree "$tree" {probe_args} \\',
            '    --image "${HORUS_SIM_IMAGE:-horus-sim:jammy-harmonic-copter-4.7.1-slim}"; then',
            '  :',
            'else',
            '  status=$?',
            '  if [[ "$status" == 2 ]]; then exit 0; fi  # Probe recorded an unsupported version.',
            '  exit "$status"',
            'fi',
        ]
        if backend == 'gta':
            script.extend([
                'ran_gta=0',
                'stop_gta() {',
                '  if (( ran_gta )); then HORUS_KOKO_LOCAL=1 bash scripts/koko/gta_game.sh stop; fi',
                '}',
                'trap stop_gta EXIT',
            ])
        script.extend([
            'run_row() {',
            '  if [[ ! -f "$out/$2/score.json" ]]; then',
            *(['    ran_gta=1'] if backend == 'gta' else []),
            '    horus-bench run-trial --plan "$out/plan.jsonl" --row "$1" --out "$out"',
            '  fi',
            '}',
        ])
        for row in block_rows:
            script.append(f'run_row {index} {shlex.quote(trial_dir(Path(), row).as_posix())}')
            index += 1
        _script(scripts / f'{block}.sh', script)
    _script(out_dir / 'run_all.sh', [
        'out="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"',
        *(f'bash "$out/scripts/{block}.sh"' for block in blocks),
    ])
    versions = {c.version.id: c.version.git for c in campaign.cells}
    _script(out_dir / 'sync_versions.sh', [
        '# Run from the laptop HORUS source checkout.',
        *(f'bash scripts/koko/bench_version.sh {version} ' +
          (f'--git {shlex.quote(rev)}' if rev is not None else '--worktree')
          for version, rev in versions.items()),
    ])
    return plan_path
