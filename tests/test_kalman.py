"""C++ Kalman filter (commoditiesq._core.kalman_filter).

Goals:
- identical to the pure-Python oracle (tests/reference/kalman.py), bit for bit;
- correct, checked independently: for a small problem the filter's
  log-likelihood equals the exact multivariate normal log-density of all
  observations stacked, computed from the joint covariance by brute force;
- missing observations (NaN) are skipped, not treated as zero;
- bad shapes are rejected.
"""

import numpy as np
import numpy.typing as npt
import pytest
from reference.kalman import kalman_filter as reference_filter

from commoditiesq.models.calibration import kalman_filter

F64 = npt.NDArray[np.float64]


def _problem(T: int, m: int, k: int, seed: int, missing: float = 0.0) -> dict[str, F64]:
    rng = np.random.default_rng(seed)
    A = np.empty((T, k, k))
    Q = np.empty((T, k, k))
    for t in range(T):
        A[t] = np.eye(k) * rng.uniform(0.5, 1.0, k) + 0.05 * rng.standard_normal((k, k))
        L = 0.1 * rng.standard_normal((k, k))
        Q[t] = L @ L.T + 0.01 * np.eye(k)
    L0 = rng.standard_normal((k, k))
    y = rng.standard_normal((T, m))
    if missing:
        y[rng.uniform(size=(T, m)) < missing] = np.nan
    return {
        "y": y,
        "Z": rng.standard_normal((T, m, k)),
        "d": rng.standard_normal((T, m)),
        "A": A,
        "c": 0.1 * rng.standard_normal((T, k)),
        "Q": Q,
        "h": rng.uniform(0.05, 0.3, m),
        "x0": rng.standard_normal(k),
        "P0": L0 @ L0.T + np.eye(k),
    }


@pytest.mark.parametrize(("T", "m", "k", "missing"), [(50, 4, 2, 0.0), (80, 3, 3, 0.2), (30, 1, 1, 0.1)])
def test_matches_reference_bit_for_bit(T: int, m: int, k: int, missing: float) -> None:
    p = _problem(T, m, k, seed=T + m + k, missing=missing)
    ll, filtered = kalman_filter(**p)
    ref_ll, ref_filtered = reference_filter(**p)
    assert ll == ref_ll
    assert np.array_equal(filtered, ref_filtered)


def _dense_loglik(p: dict[str, F64]) -> float:
    """Exact log-density of the stacked observations from their joint mean and covariance."""
    T, m = p["y"].shape
    k = p["x0"].shape[0]
    means = [p["x0"]]
    for t in range(1, T):
        means.append(p["A"][t] @ means[-1] + p["c"][t])
    cross = np.zeros((T, T, k, k))  # Cov(x_t, x_s)
    state_cov = [p["P0"]]
    for t in range(1, T):
        state_cov.append(p["A"][t] @ state_cov[-1] @ p["A"][t].T + p["Q"][t])
    for t in range(T):
        cross[t, t] = state_cov[t]
        for s in range(t + 1, T):
            prop = np.eye(k)
            for u in range(t + 1, s + 1):
                prop = p["A"][u] @ prop
            cross[s, t] = prop @ state_cov[t]
            cross[t, s] = cross[s, t].T
    rows = [(t, i) for t in range(T) for i in range(m) if not np.isnan(p["y"][t, i])]
    mu = np.array([p["d"][t, i] + p["Z"][t, i] @ means[t] for t, i in rows])
    S = np.empty((len(rows), len(rows)))
    for a, (t, i) in enumerate(rows):
        for b, (s, j) in enumerate(rows):
            S[a, b] = p["Z"][t, i] @ cross[t, s] @ p["Z"][s, j] + (p["h"][i] if a == b else 0.0)
    y = np.array([p["y"][t, i] for t, i in rows])
    sign, logdet = np.linalg.slogdet(S)
    assert sign > 0
    r = y - mu
    return float(-0.5 * (len(rows) * np.log(2 * np.pi) + logdet + r @ np.linalg.solve(S, r)))


@pytest.mark.parametrize("missing", [0.0, 0.25])
def test_equals_exact_joint_gaussian_density(missing: float) -> None:
    p = _problem(T=12, m=3, k=2, seed=11, missing=missing)
    ll, _ = kalman_filter(**p)
    assert ll == pytest.approx(_dense_loglik(p), rel=1e-10)


def test_missing_values_are_skipped_not_zero() -> None:
    p = _problem(T=20, m=2, k=2, seed=5)
    with_nan = {**p, "y": p["y"].copy()}
    with_nan["y"][7, 1] = np.nan
    as_zero = {**p, "y": p["y"].copy()}
    as_zero["y"][7, 1] = 0.0
    ll_nan, _ = kalman_filter(**with_nan)
    ll_zero, _ = kalman_filter(**as_zero)
    assert ll_nan != ll_zero
    # Skipping matches the exact density of the remaining observations.
    assert ll_nan == pytest.approx(_dense_loglik(with_nan), rel=1e-10)


def test_shape_mismatch_rejected() -> None:
    p = _problem(T=10, m=2, k=2, seed=1)
    with pytest.raises(ValueError, match="shape"):
        kalman_filter(**{**p, "Z": p["Z"][:, :, :1]})
    with pytest.raises(ValueError, match="shape"):
        kalman_filter(**{**p, "h": p["h"][:1]})
