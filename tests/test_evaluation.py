"""Forecast evaluation: each statistic is checked against an independent oracle."""

from datetime import date, timedelta

import numpy as np
import pytest
from scipy import integrate, stats

from commoditiesq import evaluation as ev
from commoditiesq.risk import kupiec as risk_kupiec


def test_point_metrics_by_hand() -> None:
    actual = np.array([1.0, 2.0, 4.0])
    predicted = np.array([2.0, 2.0, 1.0])
    assert ev.mae(actual, predicted) == pytest.approx(4 / 3)
    assert ev.rmse(actual, predicted) == pytest.approx(np.sqrt(10 / 3))
    # Scale = mean |diff| of the training series [0, 2, 3] = 1.5.
    assert ev.mase(actual, predicted, np.array([0.0, 2.0, 3.0])) == pytest.approx((4 / 3) / 1.5)
    # Seasonal naive with m=2: |4-0| and |5-1| average 4.
    assert ev.mase(actual, predicted, np.array([0.0, 1.0, 4.0, 5.0]), m=2) == pytest.approx((4 / 3) / 4)


def test_pinball_median_is_half_mae_and_quantile_minimises_it() -> None:
    rng = np.random.default_rng(0)
    y = rng.standard_normal(2001)
    f = rng.standard_normal(2001)
    assert ev.pinball(y, f, 0.5) == pytest.approx(ev.mae(y, f) / 2)
    q = 0.9
    grid = np.linspace(-3, 3, 601)
    losses = [ev.pinball(y, np.full_like(y, c), q) for c in grid]
    assert grid[int(np.argmin(losses))] == pytest.approx(np.quantile(y, q), abs=0.02)
    # Asymmetry: under-forecasting costs q, over-forecasting 1-q.
    assert ev.pinball(np.array([1.0]), np.array([0.0]), q) == pytest.approx(0.9)
    assert ev.pinball(np.array([0.0]), np.array([1.0]), q) == pytest.approx(0.1)


def test_crps_normal_equals_numerical_integral() -> None:
    for y, mu, sigma in [(0.3, 0.0, 1.0), (-2.0, 1.0, 0.5), (5.0, 4.0, 3.0)]:

        def integrand(x: float, y: float = y, mu: float = mu, sigma: float = sigma) -> float:
            return float((stats.norm.cdf(x, mu, sigma) - (x >= y)) ** 2)

        left, _ = integrate.quad(integrand, -np.inf, y)
        right, _ = integrate.quad(integrand, y, np.inf)
        crps = ev.crps_normal(np.array([y]), np.array([mu]), np.array([sigma]))
        assert crps == pytest.approx(left + right, rel=1e-6)


def test_crps_ensemble_exact_and_against_normal() -> None:
    # Two-point ensemble {0, 1} at y=0: E|X-y| = 0.5, E|X-X'| = 0.5, CRPS = 0.25.
    assert ev.crps_ensemble(np.array([0.0]), np.array([[0.0, 1.0]])) == pytest.approx(0.25)
    # A point mass reduces to absolute error.
    assert ev.crps_ensemble(np.array([2.0, -1.0]), np.array([[5.0], [1.0]])) == pytest.approx(2.5)
    # Quantile-stratified draws: a near-exact sample of N(0.5, 2^2) without Monte Carlo noise.
    y = np.array([0.3, -1.2, 2.0])
    m = 100_000
    samples = np.tile(0.5 + 2.0 * stats.norm.ppf((np.arange(m) + 0.5) / m), (3, 1))
    expected = ev.crps_normal(y, np.full(3, 0.5), np.full(3, 2.0))
    assert ev.crps_ensemble(y, samples) == pytest.approx(expected, rel=1e-4)


def test_diebold_mariano_h1_is_the_paired_t_test() -> None:
    rng = np.random.default_rng(2)
    e1 = rng.standard_normal(150)
    e2 = 1.1 * rng.standard_normal(150)
    stat, p = ev.diebold_mariano(e1, e2, h=1, loss="squared")
    t = stats.ttest_1samp(e1**2 - e2**2, 0.0)
    assert stat == pytest.approx(t.statistic, rel=1e-12)
    assert p == pytest.approx(t.pvalue, rel=1e-10)
    stat_abs, _ = ev.diebold_mariano(e1, e2, loss="absolute")
    assert stat_abs == pytest.approx(stats.ttest_1samp(np.abs(e1) - np.abs(e2), 0.0).statistic, rel=1e-12)


def test_diebold_mariano_identical_and_constant_differentials() -> None:
    e = np.array([1.0, -2.0, 0.5, 3.0])
    assert ev.diebold_mariano(e, e) == (0.0, 1.0)  # same forecast: no evidence either way
    stat, p = ev.diebold_mariano(e + 1, e, loss="identity")  # always worse by exactly 1
    assert stat == np.inf
    assert p == 0.0


def test_diebold_mariano_multi_step_by_hand() -> None:
    d = np.array([1.0, 1.2, -0.5, -0.3, 2.0, 1.8])  # loss differential (identity loss, e2 = 0)
    n, h = 6, 2
    dc = d - d.mean()
    g0, g1 = dc @ dc / n, dc[1:] @ dc[:-1] / n
    dm = d.mean() / np.sqrt((g0 + 2 * g1) / n)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat, p = ev.diebold_mariano(d, np.zeros(n), h=h, loss="identity")
    assert stat == pytest.approx(hln, rel=1e-12)
    assert p == pytest.approx(2 * stats.t.sf(abs(hln), n - 1), rel=1e-10)


def test_diebold_mariano_size_under_the_null_with_overlapping_errors() -> None:
    """h-step errors are MA(h-1); under equal accuracy the corrected test should still reject ~5%."""
    rng = np.random.default_rng(3)
    h, n, trials, rejections = 4, 200, 1500, 0
    for _ in range(trials):
        z = rng.standard_normal((2, n + h - 1))
        e = np.array([np.convolve(row, np.ones(h), "valid") for row in z])  # MA(3), same law for both
        _, p = ev.diebold_mariano(e[0], e[1], h=h)
        rejections += p < 0.05
    assert 0.03 < rejections / trials < 0.08


def test_mincer_zarnowitz() -> None:
    rng = np.random.default_rng(4)
    f = rng.standard_normal(500)
    y = f + 0.5 * rng.standard_normal(500)
    a, b, p = ev.mincer_zarnowitz(y, f)
    assert abs(a) < 0.1
    assert abs(b - 1) < 0.1
    assert p > 0.01
    _, _, p_biased = ev.mincer_zarnowitz(y + 0.3, f)
    _, b_shrunk, p_scaled = ev.mincer_zarnowitz(y, 2 * f)
    assert p_biased < 1e-6
    assert p_scaled < 1e-6
    assert b_shrunk == pytest.approx(0.5, abs=0.05)
    # The joint F test equals the restricted-vs-unrestricted SSR form computed directly, on a mild
    # bias where the p-value is informative (a large bias underflows every p to 0).
    y_mild = y + 0.05
    X = np.column_stack([np.ones(500), f])
    beta = np.linalg.lstsq(X, y_mild, rcond=None)[0]
    ssr_u = np.sum((y_mild - X @ beta) ** 2)
    ssr_r = np.sum((y_mild - f) ** 2)
    F = ((ssr_r - ssr_u) / 2) / (ssr_u / 498)
    p_mild = ev.mincer_zarnowitz(y_mild, f, cov="iid")[2]
    assert 1e-4 < p_mild < 0.9
    assert p_mild == pytest.approx(stats.f.sf(F, 2, 498), rel=1e-8)


def _newey_west_wald(y: np.ndarray, f: np.ndarray, L: int) -> float:
    """Oracle: the HAC Wald statistic for (0, 1), written out term by term."""
    n = y.size
    X = np.column_stack([np.ones(n), f])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    u = y - X @ beta
    S = np.zeros((2, 2))
    for t in range(n):
        S += u[t] ** 2 * np.outer(X[t], X[t])
    for j in range(1, L + 1):
        w = 1 - j / (L + 1)
        for t in range(j, n):
            S += w * u[t] * u[t - j] * (np.outer(X[t], X[t - j]) + np.outer(X[t - j], X[t]))
    B = np.linalg.inv(X.T @ X)
    r = beta - np.array([0.0, 1.0])
    return float(r @ np.linalg.inv(B @ S @ B) @ r)


def test_mincer_zarnowitz_hac_matches_newey_west_by_hand() -> None:
    rng = np.random.default_rng(8)
    f = rng.standard_normal(120)
    y = 0.05 + 0.95 * f + 0.5 * rng.standard_normal(120)
    for L in (0, 3, 7):
        W = _newey_west_wald(y, f, L)
        assert ev.mincer_zarnowitz(y, f, lags=L)[2] == pytest.approx(stats.f.sf(W / 2, 2, 118), rel=1e-9)


@pytest.mark.parametrize(("phi", "iid_above", "hac_below"), [(0.5, 0.15, 0.10), (0.8, 0.4, 0.18)])
def test_mincer_zarnowitz_size_with_autocorrelated_errors(
    phi: float, iid_above: float, hac_below: float
) -> None:
    """An efficient forecast whose errors are AR(1) (persistent misses) should be rejected
    about 5% of the time. The iid F test rejects 25% (phi 0.5) and 61% (phi 0.8); the HAC
    test 7% and 14% (HAC tests stay somewhat oversized when errors are very persistent)."""
    rng = np.random.default_rng(9)
    n, trials = 400, 600
    rejects = {"hac": 0, "iid": 0}
    for _ in range(trials):
        f = np.zeros(n)
        e = np.zeros(n)
        zf, ze = rng.standard_normal((2, n))
        for t in range(1, n):
            f[t] = phi * f[t - 1] + zf[t]
            e[t] = phi * e[t - 1] + ze[t]
        for cov in ("hac", "iid"):
            rejects[cov] += ev.mincer_zarnowitz(f + e, f, cov=cov)[2] < 0.05
    assert rejects["iid"] / trials > iid_above
    assert rejects["hac"] / trials < hac_below


def test_mincer_zarnowitz_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="length"):
        ev.mincer_zarnowitz(np.zeros(10), np.zeros(9))


def test_interval_coverage_uses_kupiec() -> None:
    y = np.arange(100.0)
    lower, upper = np.full(100, 5.0), np.full(100, 94.0)  # 10 misses of 100 at a 90% interval
    rate, lr, p = ev.interval_coverage(y, lower, upper, level=0.9)
    assert rate == pytest.approx(0.9)
    assert lr == pytest.approx(0.0, abs=1e-12)
    assert p == pytest.approx(1.0)
    _, _, p_bad = ev.interval_coverage(y, lower, upper, level=0.99)
    assert p_bad < 1e-4


def test_kupiec_textbook_value_and_risk_reexport() -> None:
    lr, p = ev.kupiec(10, 250, 0.99)
    assert lr == pytest.approx(12.956, abs=1e-3)
    assert p == pytest.approx(3.19e-4, rel=1e-2)
    assert risk_kupiec is ev.kupiec


def test_walk_forward_splits_never_train_on_the_test_period() -> None:
    times = np.array([date(2020, 1, 1) + timedelta(days=7 * i) for i in range(160)])
    boundaries = [date(2021, 1, 1), date(2022, 1, 1), date(2023, 1, 1)]
    splits = list(ev.walk_forward_splits(times, boundaries, embargo=timedelta(days=14)))
    assert len(splits) == 3
    covered = np.zeros(times.size, dtype=bool)
    for (train, test), start in zip(splits, boundaries, strict=True):
        assert times[train].max() < start - timedelta(days=14)
        assert times[test].min() >= start
        assert not (train & test).any()
        assert not (covered & test).any()  # test blocks are disjoint
        covered |= test
    # The last block runs to the end of the data; nothing before the first boundary is tested.
    assert covered[times >= boundaries[0]].all()
    assert not covered[times < boundaries[0]].any()
    # Expanding window: each train set contains the previous one.
    assert all((splits[i][0] <= splits[i + 1][0]).all() for i in range(2))


def test_diebold_mariano_rejects_mismatched_lengths() -> None:
    """A scalar or shorter series used to broadcast into a paired test of nothing."""
    with pytest.raises(ValueError, match="same length"):
        ev.diebold_mariano(np.ones(50), np.ones(49))
    with pytest.raises(ValueError, match="same length"):
        ev.diebold_mariano(np.ones(50), 0.0)
