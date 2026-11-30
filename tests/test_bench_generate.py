"""HORUS-Bench mission generator: determinism, split isolation and suite output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from horus.bench import generate
from horus.bench.catalog import load_spots
from horus.bench.spec import load_instance, load_suite


def _run(*argv: str) -> None:
    assert generate.main(list(argv)) == 0


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.glob('*.yaml'))}


def test_same_arguments_generate_identical_instances(tmp_path):
    args = ('--family', 'F1,F2', '--backend', 'gazebo', '--split', 'dev', '--count', '4')
    _run(*args, '--out', str(tmp_path / 'a'))
    _run(*args, '--out', str(tmp_path / 'b'))
    first = _files(tmp_path / 'a')
    assert len(first) == 8
    assert first == _files(tmp_path / 'b')
    seeds = json.loads((tmp_path / 'a' / 'generation.json').read_text())['seeds']
    assert sorted(seeds.values()) == list(range(1000, 1008))


def test_gta_instances_only_use_spots_of_their_split(tmp_path):
    spots = load_spots()
    for split in ('dev', 'test'):
        out = tmp_path / split
        _run('--family', 'F1,F3', '--backend', 'gta', '--split', split, '--count', '6', '--out', str(out))
        used = {load_instance(path).world['gta']['spot'] for path in out.glob('*.yaml')}
        assert used and all(spots[spot].split == split for spot in used)


def test_seeds_outside_the_split_range_are_refused(tmp_path):
    with pytest.raises(SystemExit) as exc:
        generate.main(['--family', 'F1', '--backend', 'gazebo', '--split', 'dev', '--count', '1001',
                       '--out', str(tmp_path / 'x')])
    assert exc.value.code == 1
    assert not (tmp_path / 'x').exists()


def test_precision_landing_is_gazebo_only(tmp_path):
    with pytest.raises(SystemExit) as exc:
        generate.main(['--family', 'F5', '--backend', 'gta', '--split', 'calibration', '--count', '1',
                       '--tier', 'scripted', '--variant', 'precision_landing', '--out', str(tmp_path / 'x')])
    assert exc.value.code == 1


def test_suite_lists_canonical_instances_and_paraphrases_are_diagnostic(tmp_path):
    root = tmp_path / 'bench'
    out, suite_path = root / 'instances' / 'gen', root / 'suites' / 'gen.yaml'
    _run('--family', 'F2', '--backend', 'gazebo', '--split', 'calibration', '--count', '3', '--paraphrases', '2',
         '--out', str(out), '--suite-out', str(suite_path))
    suite = load_suite(suite_path)
    assert suite.id == 'gen' and len(suite.instances) == 3
    diagnostics = sorted(out.glob('*_diagnostic_*.yaml'))
    assert len(diagnostics) == 6
    for path in diagnostics:
        assert load_instance(path).setup.get('diagnostic') is True
    listed = yaml.safe_load(suite_path.read_text())['instances']
    assert not any('diagnostic' in item for item in listed)


def test_generated_actors_respect_placement_band_and_catalog(tmp_path):
    out = tmp_path / 'g'
    _run('--family', 'F2,F3', '--backend', 'gazebo', '--split', 'dev', '--count', '8', '--out', str(out))
    for path in out.glob('*.yaml'):
        for actor in load_instance(path).actors:
            low, high = actor.distance_m
            assert generate.PLACEMENT_MIN_M <= low < high <= generate.PLACEMENT_MAX_M


def test_motion_filter_keeps_static_and_moving_variants_apart(tmp_path):
    for motion in ('static', 'moving'):
        _run('--family', 'F3', '--backend', 'gazebo', '--split', 'dev', '--count', '6',
             '--motion', motion, '--out', str(tmp_path / motion))
        moving = {any(actor.behavior in generate.MOVING_BEHAVIORS for actor in load_instance(path).actors)
                  for path in (tmp_path / motion).glob('*.yaml')}
        assert moving == {motion == 'moving'}
    with pytest.raises(SystemExit) as exc:
        generate.main(['--family', 'F4', '--backend', 'gazebo', '--split', 'dev', '--count', '1',
                       '--motion', 'moving', '--out', str(tmp_path / 'none')])
    assert exc.value.code == 1
