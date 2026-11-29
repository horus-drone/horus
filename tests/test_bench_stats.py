"""Tests for pre-registered HORUS-Bench statistical estimators."""

from __future__ import annotations

import math
from statistics import stdev

import pytest

from horus.bench.stats import (
    clustered_se,
    cp_lower,
    cp_upper,
    envelope,
    mcnemar_exact,
    pass_hat_k,
    wilson,
)


def test_clopper_pearson_reference_values() -> None:
    assert round(cp_lower(18, 20), 3) == 0.717
    assert round(cp_lower(19, 20), 3) == 0.784
    assert round(cp_lower(20, 20), 3) == 0.861
    assert cp_lower(0, 20) == 0.0
    assert cp_upper(20, 20) == 1.0
    assert 0.0 < cp_upper(0, 20) < 0.2
    assert cp_lower(18, 20) < 18 / 20 < cp_upper(18, 20)


def test_wilson_reference_value() -> None:
    lo, hi = wilson(16, 20)
    assert [round(lo, 3), round(hi, 3)] == [0.584, 0.919]
    assert math.isclose(wilson(0, 20)[0], 0.0, abs_tol=1e-12)
    assert math.isclose(wilson(20, 20)[1], 1.0, abs_tol=1e-12)


def test_envelope_not_established_and_fixed_sequence_runs() -> None:
    assert envelope([(0, 17, 20)]) == {"edge_ms": None, "status": "not established"}
    assert envelope([(0, 19, 19)]) == {"edge_ms": None, "status": "not established"}
    assert envelope([]) == {"edge_ms": None, "status": "not established"}

    established = envelope([(12.5, 19, 20), (1010.0, 18, 20), (3020.0, 18, 20)])
    assert established == {"edge_ms": 3020.0, "status": "established"}

    # A failing level stops the fixed-sequence run; a later pass cannot repair it.
    broken = envelope([(10.0, 19, 20), (1000.0, 17, 20), (3000.0, 20, 20)])
    assert broken == {"edge_ms": 10.0, "status": "established"}

    # Clean failure means the envelope is not established even if later levels pass.
    clean_failed = envelope([(0.0, 17, 20), (1000.0, 20, 20)])
    assert clean_failed == {"edge_ms": None, "status": "not established"}


def test_mcnemar_exact() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert math.isclose(mcnemar_exact(10, 0), 2 * (0.5**10), rel_tol=1e-9)
    assert math.isclose(mcnemar_exact(0, 10), mcnemar_exact(10, 0), rel_tol=1e-12)
    assert math.isclose(mcnemar_exact(8, 1), 2 * (1 + 9) * (0.5**9), rel_tol=1e-9)
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_pass_hat_k() -> None:
    assert pass_hat_k(4, 4, 1) == 1.0
    assert pass_hat_k(4, 4, 4) == 1.0
    assert pass_hat_k(3, 4, 1) == 0.75
    assert pass_hat_k(3, 4, 2) == 0.5
    assert pass_hat_k(3, 4, 3) == 0.25
    assert pass_hat_k(3, 4, 4) == 0.0
    assert pass_hat_k(0, 4, 1) == 0.0
    with pytest.raises(ValueError):
        pass_hat_k(3, 4, 5)
    with pytest.raises(ValueError):
        pass_hat_k(3, 4, 0)


def test_clustered_se_sanity() -> None:
    assert clustered_se([1.0, 1.0, 1.0, 1.0], ["a", "a", "b", "b"]) == 0.0

    # With one observation per cluster, finite-cluster sandwich SE matches standard sample mean SE.
    vals = [0.0, 1.0, 1.0, 0.0, 1.0]
    unclustered = clustered_se(vals, list(range(len(vals))))
    expected_se = stdev(vals) / math.sqrt(len(vals))
    assert math.isclose(unclustered, expected_se, rel_tol=1e-12)

    # Repeating perfectly correlated observations inside each cluster keeps SE at the cluster-level SE,
    # strictly larger than treating the duplicated observations as independent.
    dup_vals = [v for v in vals for _ in range(4)]
    dup_clusters = [c for c in range(len(vals)) for _ in range(4)]
    se_clustered = clustered_se(dup_vals, dup_clusters)
    se_naive = clustered_se(dup_vals, list(range(len(dup_vals))))
    assert math.isclose(se_clustered, expected_se, rel_tol=1e-12)
    assert se_clustered > se_naive

    with pytest.raises(ValueError):
        clustered_se([1.0, 0.0], ["only_one", "only_one"])
    with pytest.raises(ValueError):
        clustered_se([1.0], ["a", "b"])
