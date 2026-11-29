from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import yaml

from horus.bench import campaign, cli
from horus.bench.campaign_types import TrialRow, trial_dir
from horus.bench.report import compare, render_report


def _yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding='utf-8')


@pytest.fixture
def matrix(tmp_path):
    bench = tmp_path / 'bench'
    for backend, world in (
        ('gazebo', {'canonical': 'horus_indoor'}),
        ('gta', {'gta': {'spot': 'legion_square', 'ambient': 'controlled'}}),
    ):
        _yaml(bench / 'instances' / f'{backend}.yaml', {
            'id': backend, 'family': 'F1', 'world': world, 'prompt': 'Take off and land.',
            'expect': {'status': 'done', 'landing_ne': [0, 0]}, 'budget_sim_s': 60,
        })
    suite = {
        'id': 'mixed', 'tier': 'model', 'families': ['F1'],
        'instances': ['instances/*.yaml'], 'arms': [{'id': 'baseline'}],
        'impairments': [{'id': 'clean', 'up': 0, 'down': 0}, {'id': 'delay', 'up': 1, 'down': 1}],
    }
    _yaml(bench / 'suites' / 'mixed.yaml', suite)
    # The same clean trial planned in a second suite remains a single independent sample.
    _yaml(bench / 'suites' / 'overlap.yaml', {**suite, 'id': 'overlap', 'impairments': suite['impairments'][:1]})
    raw = {
        'versions': [{'id': 'release', 'git': 'origin/main'}, {'id': 'wip', 'worktree': True}],
        'models': [{'id': 'flash', 'commander': {'provider': 'omp', 'omp_model': 'deepseek-v4.1-flash'}},
                   {'id': 'claude', 'commander': {'provider': 'claude-code', 'claude_model': 'sonnet'}}],
        'configs': ['baseline', {'id': 'no_pilot', 'crew': 'no_pilot'}],
        'worlds': ['gta', 'gazebo'], 'suites': ['mixed', 'overlap'], 'matrix': 'full', 'repeats': 2,
        'compare': [['release.flash.baseline.gazebo', 'wip.flash.baseline.gazebo']],
    }
    path = bench / 'campaigns' / 'trial.yaml'
    _yaml(path, raw)
    return path, raw


def _rows(path: Path) -> list[TrialRow]:
    return [TrialRow(**json.loads(line)) for line in path.read_text(encoding='utf-8').splitlines()]


def test_matrix_stable_backend_order_and_paired_instances(matrix, tmp_path):
    path, _ = matrix
    out = tmp_path / 'plan output'
    plan_file = campaign.plan(path, out)
    rows = _rows(plan_file)
    counts = Counter(r.cell for r in rows)
    assert len(counts) == 2 * 2 * 2 * 2
    assert len(rows) == 64
    assert set(counts.values()) == {4}
    assert 'release.flash.baseline.gta' in counts
    assert 'wip.claude.no_pilot.gazebo' in counts
    assert [(r.world_backend, r.version_id) for r in rows[::16]] == [
        ('gazebo', 'release'), ('gazebo', 'wip'), ('gta', 'release'), ('gta', 'wip'),
    ]
    for cell in counts:
        cell_rows = [r for r in rows if r.cell == cell]
        assert {(Path(r.instance_path).stem, r.impairment['id'], r.repeat) for r in cell_rows} == {
            (cell.rsplit('.', 1)[1], impairment, repeat)
            for impairment in ('clean', 'delay') for repeat in range(2)
        }
        assert all(Path(r.sut_tree).name == r.version_id for r in cell_rows)
    assert campaign.plan(path, out) == plan_file
    assert _rows(plan_file) == rows
    for script in sorted(out.rglob('*.sh')):
        subprocess.run(['bash', '-n', script], check=True)


def test_explicit_matrix_and_strict_schema(matrix, tmp_path):
    path, raw = matrix
    raw.update(matrix=[{'version': 'wip', 'model': 'flash', 'config': 'no_pilot', 'world': 'gta'},
                       'release.claude.baseline.gazebo'], compare=[])
    _yaml(path, raw)
    rows = _rows(campaign.plan(path, tmp_path / 'out'))
    assert [r.cell for r in rows] == ['release.claude.baseline.gazebo'] * 4 + ['wip.flash.no_pilot.gta'] * 4
    with pytest.raises(ValueError, match='unknown matrix cell'):
        _yaml(path, {**raw, 'matrix': ['wip.flash.nope.gta']})
        campaign.load_campaign(path)
    with pytest.raises(ValueError, match="unknown key 'modelz'"):
        _yaml(path, {**raw, 'modelz': []})
        campaign.load_campaign(path)
    with pytest.raises(ValueError, match='different campaign plan'):
        _yaml(path, {**raw, 'repeats': 1})
        campaign.plan(path, tmp_path / 'out')


def test_generated_run_all_executes_pending_rows_and_resumes(matrix, tmp_path, monkeypatch):
    path, raw = matrix
    raw.update(matrix=['wip.flash.baseline.gta', 'release.flash.baseline.gazebo'], compare=[])
    _yaml(path, raw)
    versions = tmp_path / 'horus-bench-v'
    for version in ('release', 'wip'):
        (versions / version).mkdir(parents=True)
    monkeypatch.setattr(campaign, '_version_root', lambda: str(versions))
    out = tmp_path / 'plan output'
    rows = _rows(campaign.plan(path, out))
    completed = trial_dir(out, rows[0])
    completed.mkdir(parents=True)
    (completed / 'score.json').write_text('{}', encoding='utf-8')
    fake = tmp_path / 'horus-bench'
    fake.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
with open(os.environ['COMMANDS'], 'a') as log:
    if sys.argv[1:3] == ['campaign', 'probe']:
        log.write('probe ' + sys.argv[sys.argv.index('--backend') + 1] + '\\n')
    elif sys.argv[1] == 'run-trial':
        row_index = int(sys.argv[sys.argv.index('--row') + 1])
        lines = pathlib.Path(sys.argv[sys.argv.index('--plan') + 1]).read_text().splitlines()
        row = json.loads(lines[row_index])
        log.write(f"{row['world_backend']} {row_index}\\n")
        dest = pathlib.Path(sys.argv[sys.argv.index('--out') + 1]) / row['cell'] / row['trial_id']
        dest.mkdir(parents=True)
        (dest / 'score.json').write_text('{}')
    else:
        sys.exit(1)
''', encoding='utf-8')
    fake.chmod(0o755)
    gta = tmp_path / 'scripts/koko/gta_game.sh'
    gta.parent.mkdir(parents=True)
    gta.write_text('[[ "$1" == stop && "$HORUS_KOKO_LOCAL" == 1 ]] && echo "gta stop" >> "$COMMANDS"\n',
                   encoding='utf-8')
    log = tmp_path / 'commands'
    env = {**os.environ, 'PATH': f'{tmp_path}:{os.environ["PATH"]}', 'COMMANDS': str(log)}
    command = ['bash', out / 'run_all.sh']
    subprocess.run(command, check=True, env=env, cwd=tmp_path)
    expected = ['probe gazebo', 'gazebo 1', 'gazebo 2', 'gazebo 3',
                'probe gta', 'gta 4', 'gta 5', 'gta 6', 'gta 7', 'gta stop']
    assert log.read_text().splitlines() == expected
    subprocess.run(command, check=True, env=env, cwd=tmp_path)
    assert log.read_text().splitlines() == [*expected, 'probe gazebo', 'probe gta']


def test_probe_refuses_unbenchable_version(matrix, tmp_path, capsys):
    path, _ = matrix
    tree = tmp_path / 'old'
    config = tree / 'horus' / 'config.py'
    config.parent.mkdir(parents=True)
    config.write_text('''
class ServerSettings:
    host: str = 'localhost'
class CommanderSettings:
    evidence_log: bool = False
class PerceptionSettings:
    point_compensation: str = 'full'
''', encoding='utf-8')
    mcp = config.parent / 'mcp_server'
    mcp.mkdir()
    (mcp / 'flight.py').write_text('\n'.join(f'def {name}(): pass' for name in
                                            sorted(campaign.FAMILY_TOOLS['F1'] | {'get_state'})), encoding='utf-8')
    record = tmp_path / 'out' / 'probes' / 'gazebo-old.json'
    assert cli.main(['campaign', 'probe', str(path), '--tree', str(tree), '--backend', 'gazebo',
                     '--record', str(record)]) == 2
    assert json.loads(record.read_text()) == {'missing': ['server.evidence_log']}
    assert 'not benchable: server.evidence_log' in capsys.readouterr().out
    config.write_text(config.read_text().replace("    host: str = 'localhost'", '    evidence_log: bool = False'))
    assert cli.main(['campaign', 'probe', str(path), '--tree', str(tree), '--backend', 'gazebo',
                     '--record', str(record)]) == 0
    assert json.loads(record.read_text()) == {'missing': []}


def _json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def _score(path, instance, success, *, cell=None, arm='baseline', repeat=0, valid=True,
           impairment=None, **extra):
    _json(path / 'manifest.json', {
        'family': 'F1', 'instance_id': instance, 'cell': cell, 'arm': {'id': arm}, 'repeat': repeat,
        'impairment': impairment or {'id': 'clean', 'up_ms': 0}, **extra,
    })
    _json(path / 'score.json', {'valid': valid, 'success': success, 'measured': {'one_way_up_ms_p50': 3}})


def test_compare_mcnemar_holm_costs_and_refusals(tmp_path):
    a, b, c, old = (f'{version}.model.baseline.gazebo' for version in ('a', 'b', 'c', 'old'))
    _json(tmp_path / 'campaign.json', {'compare': [[a, b], [a, c]], 'cells': {
        cell: {'block': f'gazebo-{version}', 'families': ['F1']}
        for version, cell in zip(('a', 'b', 'c', 'old'), (a, b, c, old))
    }})
    _json(tmp_path / 'probes/gazebo-old.json', {'missing': ['server.evidence_log']})
    for i in range(20):
        for cell, succeeded in ((a, True), (b, i >= 6), (c, i >= 5)):
            _score(tmp_path / cell / f'run-{i}', f'instance-{i}', succeeded, cell=cell)
    late = tmp_path / a / 'repeat'
    _score(late, 'instance-0', True, cell=a, repeat=1,
           mission_started_at='2026-11-23T00:00:00Z', mission_ended_at='2026-11-23T00:00:02.500Z')
    _score(tmp_path / b / 'repeat', 'instance-0', False, cell=b, repeat=2)
    _score(tmp_path / c / 'repeat', 'instance-0', False, cell=c, repeat=1, valid=False)
    (late / 'commander-events.jsonl').write_text(
        '\n'.join(json.dumps(e) for e in ({'kind': 'tool_use'}, {'kind': 'tool_result'},
                                        {'kind': 'final_result', 'usage': {'input_tokens': 40, 'output_tokens': 10}})),
        encoding='utf-8',
    )
    html = compare(tmp_path)
    assert f'<td>{a}</td><td>{b}</td><td>20</td><td>6</td><td>0</td><td>0.03125</td><td>0.0625</td>' in html
    assert f'<td>{a}</td><td>{c}</td><td>20</td><td>5</td><td>0</td><td>0.0625</td><td>0.0625</td>' in html
    assert '<td>20/20</td><td>1.000</td><td>0.861</td><td>[0.839, 1.000]</td><td>3.0 ms</td>' in html
    assert '<td>2.5 (1/21 trials)</td><td>2 (1/21 trials)</td><td>50 (1/21 trials)</td>' in html
    assert f'<td>{old}</td><td>not benchable: server.evidence_log</td>' in html
    assert cli.main(['compare', str(tmp_path)]) == 0
    assert (tmp_path / 'compare.html').read_text(encoding='utf-8') == html


def test_legacy_report_groups_headline_burst_and_cuts_by_arm(tmp_path):
    for arm in ('baseline', 'no_pilot'):
        for impairment in ({'id': 'clean'}, {'id': 'burst', 'loss_pct': 3}, {'id': 'cut', 'cuts_s': [10]}):
            _score(tmp_path / f'{arm}-{impairment["id"]}', 'instance', arm == 'baseline', arm=arm,
                   impairment=impairment)
    html = render_report(tmp_path)
    assert 'Family F1 · baseline' in html and 'Family F1 · no_pilot' in html
    for impairment in ('burst', 'cut'):
        assert f'<td>baseline</td><td>F1</td><td>{impairment}</td><td>1/1</td>' in html
        assert f'<td>no_pilot</td><td>F1</td><td>{impairment}</td><td>0/1</td>' in html
    assert '<td>1/2</td>' not in html


def test_preflight_accepts_provider_models_from_grouped_omp_listing(monkeypatch):
    from horus.bench import run

    # Shape of `omp models` (omp 18/19): the provider heads its table, never the model row.
    listing = """github-copilot (2)
┌───────────────────────────┬─────────┐
│ model                     │ context │
├───────────────────────────┼─────────┤
│ deepseek-ai/deepseek-v4.1-flash │ 1M │
└───────────────────────────┴─────────┘
opencode-go (1)
┌────────────────────┬─────────┐
│ model              │ context │
├────────────────────┼─────────┤
│ deepseek-v4.1-flash │      1M │
└────────────────────┴─────────┘
"""
    monkeypatch.setattr(run, "run_command",
                        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=listing))
    commander = {"provider": "omp", "omp_model": "opencode-go/deepseek-v4.1-flash"}
    assert run.preflight_models([commander]) == []
    missing = run.preflight_models([{"provider": "omp", "omp_model": "nvidia/deepseek-v4.1-flash"}])
    assert missing == ["omp has no configured model 'nvidia/deepseek-v4.1-flash'"]
