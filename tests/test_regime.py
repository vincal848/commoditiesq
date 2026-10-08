"""Regime switching: C++ Hamilton filter and the two-regime AR(1) model for spiky prices.

Goals:
- the C++ filter equals the pure-Python oracle bit for bit;
- it is correct, checked independently: its log-likelihood equals a brute-force
  sum over every possible regime path for short series;
- RegimeSwitching recovers known parameters within 4 standard errors and
  classifies regimes correctly on simulated data; regime 0 is always the
  calm one (label switching resolved);
- invalid parameters are rejected.
"""

import itertools
import math

import numpy as np
import numpy.typing as npt
import pytest
from reference.hamilton import hamilton_filter as reference_filter

from commoditiesq.models import RegimeSwitching
from commoditiesq.models.calibration import hamilton_filter

F64 = npt.NDArray[np.float64]


def _problem(T: int, K: int, seed: int) -> tuple[F64, F64, F64]:
    rng = np.random.default_rng(seed)
    logeta = rng.normal(-1.0, 2.0, (T, K))
    P = rng.uniform(0.1, 1.0, (K, K))
    P /= P.sum(axis=1, keepdims=True)
    pi0 = rng.uniform(0.1, 1.0, K)
    return logeta, P, pi0 / pi0.sum()


@pytest.mark.parametrize(("T", "K"), [(200, 2), (150, 3)])
def test_matches_reference_bit_for_bit(T: int, K: int) -> None:
    logeta, P, pi0 = _problem(T, K, seed=T + K)
    ll, filtered = hamilton_filter(logeta, P, pi0)
    ref_ll, ref_filtered = reference_filter(logeta, P, pi0)
    assert ll == ref_ll
    assert np.array_equal(filtered, ref_filtered)
    assert np.allclose(filtered.sum(axis=1), 1.0)


@pytest.mark.parametrize(("T", "K"), [(8, 2), (6, 3)])
def test_equals_brute_force_over_regime_paths(T: int, K: int) -> None:
    logeta, P, pi0 = _problem(T, K, seed=3 * T + K)
    total = 0.0
    for path in itertools.product(range(K), repeat=T):
        p = pi0[path[0]] * math.exp(logeta[0, path[0]])
        for t in range(1, T):
            p *= P[path[t - 1], path[t]] * math.exp(logeta[t, path[t]])
        total += p
    ll, _ = hamilton_filter(logeta, P, pi0)
    assert ll == pytest.approx(math.log(total), rel=1e-12)


def test_shapes_validated() -> None:
    logeta, P, pi0 = _problem(10, 2, seed=1)
    with pytest.raises(ValueError, match="shape"):
        hamilton_filter(logeta, P[:1], pi0)


TRUE = RegimeSwitching(
    c0=3.5 * (1 - 0.97), phi0=0.97, sigma0=0.05, c1=4.2 * (1 - 0.5), phi1=0.5, sigma1=0.30, p00=0.97, p11=0.80
)


def test_simulation_spends_the_stationary_share_in_each_regime() -> None:
    _, regimes = TRUE.simulate(x0=3.5, n_steps=200_000, n_paths=1, seed=2)
    share_spike = regimes.mean()
    stationary = (1 - TRUE.p00) / (2 - TRUE.p00 - TRUE.p11)
    assert share_spike == pytest.approx(stationary, abs=0.01)


def test_recovers_parameters_and_regimes() -> None:
    x, regimes = TRUE.simulate(x0=3.5, n_steps=3000, n_paths=1, seed=7)
    res = RegimeSwitching.fit(x[0])
    assert res.converged
    for name in ("phi0", "sigma0", "sigma1", "p00", "p11"):
        est, se, truth = res.params[name], res.stderr[name], getattr(TRUE, name)
        assert abs(est - truth) < 4 * se, (name, est, truth, se)
    # filtered[t] is P(regime | data to t) for observation t + 1 (the first value only conditions).
    guess = (res.filtered[:, 1] > 0.5).astype(int)
    assert (guess == regimes[0, 1:]).mean() > 0.9


def test_regime_zero_is_the_calm_one() -> None:
    swapped = RegimeSwitching(
        c0=TRUE.c1, phi0=TRUE.phi1, sigma0=TRUE.sigma1, c1=TRUE.c0, phi1=TRUE.phi0, sigma1=TRUE.sigma0,
        p00=TRUE.p11, p11=TRUE.p00,
    )  # fmt: skip
    x, _ = TRUE.simulate(x0=3.5, n_steps=1500, n_paths=1, seed=9)
    res = RegimeSwitching.fit(x[0], start=swapped)
    assert res.params["sigma0"] < res.params["sigma1"]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [("p00", 1.0, "p00"), ("p11", 0.0, "p11"), ("phi0", 1.0, "phi0"), ("sigma1", -0.1, "sigma1")],
)
def test_invalid_parameters(field: str, value: float, match: str) -> None:
    import dataclasses

    with pytest.raises(ValueError, match=match):
        dataclasses.replace(TRUE, **{field: value})
