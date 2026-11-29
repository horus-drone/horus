"""Pre-registered estimators, using only the Python standard library."""

from __future__ import annotations

from math import comb, fsum, sqrt
from statistics import NormalDist
from typing import Hashable, Sequence


def _counts(x: int, n: int) -> None:
    if type(x) is not int or type(n) is not int or not 0 <= x <= n or n == 0:
        raise ValueError('expected integer counts 0 <= x <= n with n > 0')


def _alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError('alpha must lie in (0, 1)')


def wilson(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Return the two-sided Wilson score interval for a proportion."""
    _counts(x, n)
    _alpha(alpha)
    p = x / n
    z = NormalDist().inv_cdf(1 - alpha / 2)
    weight = z * z / n
    centre = (p + weight / 2) / (1 + weight)
    radius = z * sqrt(p * (1 - p) / n + weight / (4 * n)) / (1 + weight)
    return max(0.0, centre - radius), min(1.0, centre + radius)


def _binom_cdf(x: int, n: int, p: float) -> float:
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return float(x == n)
    # Use log probabilities to avoid overflow and avoid multiplying an underflowed power
    # by a large binomial coefficient at larger sample sizes.
    from math import exp, log, log1p
    lp, lq = log(p), log1p(-p)
    return fsum(exp(log(comb(n, j)) + j * lp + (n - j) * lq) for j in range(x + 1))


def _bisect_cdf(x: int, n: int, target: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(53):
        mid = (lo + hi) / 2
        if _binom_cdf(x, n, mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_lower(x: int, n: int, alpha: float = 0.05) -> float:
    """One-sided exact Clopper–Pearson lower bound."""
    _counts(x, n)
    _alpha(alpha)
    return 0.0 if x == 0 else 1 - _bisect_cdf(n - x, n, alpha)


def cp_upper(x: int, n: int, alpha: float = 0.05) -> float:
    """One-sided exact Clopper–Pearson upper bound."""
    _counts(x, n)
    _alpha(alpha)
    return 1.0 if x == n else _bisect_cdf(x, n, alpha)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant-pair counts."""
    if type(b) is not int or type(c) is not int or min(b, c) < 0:
        raise ValueError('discordant pair counts must be nonnegative integers')
    return min(1.0, 2 * _binom_cdf(min(b, c), b + c, .5))


def clustered_se(values: Sequence[float], clusters: Sequence[Hashable]) -> float:
    """Finite-cluster corrected sandwich standard error of the sample mean."""
    if len(values) != len(clusters) or not values:
        raise ValueError('values and cluster labels must be nonempty and have equal length')
    mean = fsum(values) / len(values)
    residual_by_cluster: dict[Hashable, float] = {}
    for value, cluster in zip(values, clusters):
        residual_by_cluster[cluster] = residual_by_cluster.get(cluster, 0.0) + value - mean
    count = len(residual_by_cluster)
    if count < 2:
        raise ValueError('at least two independent clusters are required')
    return sqrt(count / (count - 1) * fsum(total * total for total in residual_by_cluster.values())) / len(values)


def pass_hat_k(c: int, n: int, k: int) -> float:
    """Probability that k draws without replacement from n repeats all passed (pass^k)."""
    _counts(c, n)
    if type(k) is not int or not 1 <= k <= n:
        raise ValueError('k must be an integer in [1, n]')
    return comb(c, k) / comb(n, k)


def envelope(levels: list[tuple[float, int, int]], tau: float = .70,
             n_min: int = 20) -> dict[str, float | str | None]:
    """Take the unbroken passing prefix in pre-registered order (clean first)."""
    edge = None
    for measured_ms, successes, count in levels:
        if count < n_min or cp_lower(successes, count) < tau:
            break
        edge = measured_ms
    return {'edge_ms': edge, 'status': 'established' if edge is not None else 'not established'}
