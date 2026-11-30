"""Tests for strict HORUS-Bench YAML suite and instance validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from horus.bench.spec import load_instance, load_suite

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _base_instance() -> dict[str, Any]:
    return {
        "id": "f1_basic",
        "family": "F1",
        "world": {"canonical": "horus_indoor"},
        "actors": [
            {
                "name": "target_car",
                "model": "hatchback_red",
                "role": "target",
                "description": "red hatchback",
                "behavior": "static",
            }
        ],
        "prompt": "Fly to the checkpoint and land safely.",
        "setup": {"takeoff_up_m": 2.0},
        "schedule": [{"at_sim_s": 5.0, "action": "emergency_hold"}],
        "expect": {"status": "done", "arrival_neu": [2.0, 0.0, 2.0]},
        "budget_sim_s": 60.0,
    }


def _base_suite(instance_rel: str = "instances/F1/f1_basic.yaml") -> dict[str, Any]:
    return {
        "id": "smoke_test",
        "tier": "model",
        "families": ["F1"],
        "instances": [instance_rel],
        "arms": [{"id": "baseline", "config_overrides": {}, "crew": "full"}],
        "impairments": [{"id": "clean", "up": 0, "down": 0}],
        "n_per_condition": 1,
        "tau": 0.70,
        "split": "smoke",
    }


def test_valid_suite_and_instance_roundtrip(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    _write_yaml(bench / "instances/F1/f1_basic.yaml", _base_instance())
    suite_path = _write_yaml(bench / "suites/smoke.yaml", _base_suite())

    suite = load_suite(suite_path)
    assert suite.id == "smoke_test"
    assert suite.tier == "model"
    assert suite.families == ("F1",)
    assert len(suite.instances) == 1
    assert suite.instances[0].id == "f1_basic"
    assert suite.instances[0].backend == "gazebo"
    assert suite.impairments[0].up_ms == 0


def test_builtin_world_is_its_own_backend(tmp_path: Path) -> None:
    data = _base_instance()
    data["world"] = {"builtin": {"scene": "indoor_sar", "seed": 42}}
    path = _write_yaml(tmp_path / "inst.yaml", data)

    instance = load_instance(path)

    assert instance.backend == "builtin"
    assert instance.world == {"builtin": {"scene": "indoor_sar", "seed": 42}}


@pytest.mark.parametrize(
    "world",
    [
        {"builtin": {"scene": "indoor_sar"}},
        {"builtin": {"scene": "indoor_sar", "seed": 42}, "canonical": "horus_indoor"},
        {"builtin": {"scene": "", "seed": 42}},
        {"builtin": {"scene": "indoor_sar", "seed": -1}},
    ],
)
def test_builtin_world_validation(tmp_path: Path, world: dict[str, Any]) -> None:
    data = _base_instance()
    data["world"] = world
    path = _write_yaml(tmp_path / "inst.yaml", data)
    with pytest.raises(ValueError):
        load_instance(path)


@pytest.mark.parametrize(
    "section,extra",
    [
        ("top", {"unknown_field": 1}),
        ("world", {"extra_world_key": True}),
        ("actor", {"bogus": "x"}),
        ("setup", {"mystery_setup": 3}),
        ("expect", {"mystery_expect": True}),
        ("schedule", {"extra_sched": 1}),
    ],
)
def test_instance_rejects_unknown_keys(tmp_path: Path, section: str, extra: dict[str, Any]) -> None:
    data = _base_instance()
    if section == "top":
        data.update(extra)
    elif section == "actor":
        data["actors"][0].update(extra)
    elif section == "schedule":
        data["schedule"][0].update(extra)
    else:
        data[section].update(extra)
    path = _write_yaml(tmp_path / "inst.yaml", data)
    with pytest.raises(ValueError, match="unknown key"):
        load_instance(path)


@pytest.mark.parametrize(
    "section,extra",
    [
        ("top", {"unexpected_suite_key": "nope"}),
        ("arm", {"unexpected_arm_key": 1}),
        ("impairment", {"unexpected_imp_key": 1}),
    ],
)
def test_suite_rejects_unknown_keys(tmp_path: Path, section: str, extra: dict[str, Any]) -> None:
    bench = tmp_path / "bench"
    _write_yaml(bench / "instances/F1/f1_basic.yaml", _base_instance())
    suite_data = _base_suite()
    if section == "top":
        suite_data.update(extra)
    elif section == "arm":
        suite_data["arms"][0].update(extra)
    else:
        suite_data["impairments"][0].update(extra)
    path = _write_yaml(bench / "suites/bad.yaml", suite_data)
    with pytest.raises(ValueError, match="unknown key"):
        load_suite(path)


def test_duplicate_yaml_keys_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text("id: a\nid: b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        load_instance(path)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("family", "F9"),
        lambda d: d.__setitem__("world", {"canonical": "horus_mars"}),
        lambda d: d.__setitem__("world", {"canonical": "horus_indoor", "seed": 1000}),
        lambda d: d.__setitem__("world", {"kind": "desert", "stratum": "baseline", "seed": 1001}),
        lambda d: d.__setitem__("world", {"kind": "urban", "stratum": "extreme", "seed": 1001}),
        lambda d: d["actors"][0].__setitem__("role", "villain"),
        lambda d: d["actors"][0].__setitem__("behavior", "teleport"),
        lambda d: d["schedule"][0].__setitem__("action", "self_destruct"),
        lambda d: d["expect"].__setitem__("status", "maybe"),
    ],
)
def test_instance_enum_validation(tmp_path: Path, mutator: Any) -> None:
    data = _base_instance()
    mutator(data)
    path = _write_yaml(tmp_path / "bad_enum.yaml", data)
    with pytest.raises(ValueError):
        load_instance(path)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("tier", "hybrid"),
        lambda d: d.__setitem__("split", "prod"),
        lambda d: d.__setitem__("families", ["F9"]),
        lambda d: d["arms"][0].__setitem__("crew", "solo"),
        lambda d: d["impairments"][0].update({"loss": "5%", "gemodel": ["1%", "25%", "100%", "0%"]}),
    ],
)
def test_suite_enum_and_constraint_validation(tmp_path: Path, mutator: Any) -> None:
    bench = tmp_path / "bench"
    _write_yaml(bench / "instances/F1/f1_basic.yaml", _base_instance())
    suite_data = _base_suite()
    mutator(suite_data)
    path = _write_yaml(bench / "suites/bad_enum.yaml", suite_data)
    with pytest.raises(ValueError):
        load_suite(path)


def test_repo_suites_validate_when_present() -> None:
    suites_dir = REPO_ROOT / "bench" / "suites"
    instances_dir = REPO_ROOT / "bench" / "instances"
    suite_files = sorted(suites_dir.glob("*.yaml")) if suites_dir.is_dir() else []
    instance_files = sorted(instances_dir.rglob("*.yaml")) if instances_dir.is_dir() else []
    if not suite_files or not instance_files:
        return
    for suite_path in suite_files:
        suite = load_suite(suite_path)
        assert suite.id
        assert suite.instances
