"""Whole-curve models: PCA of futures returns and the Clewlow-Strickland multi-factor forward model.

Goals:
- contract_returns uses same-contract day-over-day returns, so no roll
  (switching from an expiring contract to the next) is ever counted as a move;
- PCA recovers a known factor structure; on real CL data the first factor
  is a parallel "level" move explaining most variance and the second is a slope;
- Clewlow-Strickland: dF/F = sum_k sigma_k(T - t) dW_k under Q.
  Every simulated forward is a martingale, log variances and correlations
  match the vol functions, expired contracts stop moving, and vols built
  from PCA reproduce the return covariance.
"""

import gzip
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.curves import ForwardCurve
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.models import ClewlowStrickland, contract_returns, pca

FIXTURES = Path(__file__).parent / "fixtures"


def _cl(start: date, end: date) -> pl.DataFrame:
    raw = {
        f"CL{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES['CL'][n - 1]}.xls.gz").read_bytes())
        for n in range(1, 5)
    }
    return fetcher("futures_settlements", "eia").transform(raw, FuturesQuery(start, end, ("CL",), 4))


# --- returns -------------------------------------------------------------------------------------


def test_contract_returns_never_span_a_roll() -> None:
    frame = _cl(date(2023, 6, 14), date(2023, 6, 26))  # CLN23 expires 20 Jun 2023
    dates, r = contract_returns(frame, "CL")
    settle = {(row["trade_date"], row["contract"]): row["settle"] for row in frame.iter_rows(named=True)}
    day = dates.tolist().index(date(2023, 6, 21))  # first day CLQ23 is contract 1
    expected = np.log(settle[(date(2023, 6, 21), "CLQ23")] / settle[(date(2023, 6, 20), "CLQ23")])
    assert r[day, 0] == pytest.approx(expected, abs=1e-12)
    assert r.shape == (len(dates), 4)


# --- PCA -----------------------------------------------------------------------------------------


def test_pca_recovers_known_factors() -> None:
    rng = np.random.default_rng(0)
    m = 6
    level = np.ones(m) / np.sqrt(m)
    slope = np.linspace(-1, 1, m)
    slope /= np.linalg.norm(slope)
    T = 5000
    r = np.outer(rng.normal(0, 0.02, T), level) + np.outer(rng.normal(0, 0.006, T), slope)
    r += rng.normal(0, 0.0005, (T, m))
    res = pca(r, periods_per_year=1)
    assert abs(res.loadings[:, 0] @ level) > 0.999
    assert abs(res.loadings[:, 1] @ slope) > 0.99
    assert res.explained[0] == pytest.approx(0.02**2 / (0.02**2 + 0.006**2 + m * 0.0005**2), abs=0.01)
    assert np.isclose(res.explained.sum(), 1.0)
    assert np.all(np.diff(res.variances) <= 0)  # sorted, largest first


def test_crude_curve_moves_mostly_in_parallel() -> None:
    _, r = contract_returns(_cl(date(2015, 1, 1), date(2024, 4, 5)), "CL")
    res = pca(r[np.all(np.isfinite(r), axis=1)])
    assert res.explained[0] > 0.9
    level, slope = res.loadings[:, 0], res.loadings[:, 1]
    assert np.all(level > 0) or np.all(level < 0)
    assert np.sign(slope[0]) != np.sign(slope[-1])


# --- Clewlow-Strickland --------------------------------------------------------------------------

ASOF = date(2026, 1, 2)


def _curve() -> ForwardCurve:
    starts = [date(2026, m, 1) for m in range(3, 9)]
    ends = [date(2026, m + 1, 1) for m in range(3, 9)]
    return ForwardCurve(
        ASOF,
        tuple(f"M{m}" for m in range(3, 9)),
        np.array(starts, dtype="datetime64[D]"),
        np.array([e - timedelta(days=1) for e in ends], dtype="datetime64[D]"),
        np.array([70.0, 70.5, 71.0, 71.2, 71.0, 70.8]),
        "USD/bbl",
    )


FLAT = ClewlowStrickland(tenors=np.array([0.0, 2.0]), vols=np.array([[0.30, 0.30], [0.10, 0.10]]))


def test_forwards_are_martingales() -> None:
    curve = _curve()
    sim = FLAT.evolve(curve, np.linspace(0, 0.15, 16), 100_000, seed=1)
    F_end = sim[:, -1, :]
    se = F_end.std(axis=0, ddof=1) / np.sqrt(F_end.shape[0])
    assert np.all(np.abs(F_end.mean(axis=0) - curve.price) < 4 * se)


def test_flat_vols_give_exact_variance_and_correlation() -> None:
    curve = _curve()
    t = 0.1
    sim = FLAT.evolve(curve, np.array([0.0, t]), 200_000, seed=2)
    log_f = np.log(sim[:, -1, :])
    assert np.allclose(log_f.var(axis=0), (0.30**2 + 0.10**2) * t, rtol=0.02)
    # Both factors load equally on every contract: perfectly correlated moves.
    assert np.corrcoef(log_f[:, 0], log_f[:, -1])[0, 1] > 0.999


def test_expired_contracts_stop_moving() -> None:
    curve = _curve()
    # The first contract starts delivery on 1 Mar 2026, 58 days after asof.
    sim = FLAT.evolve(curve, np.array([0.0, 0.1, 0.2, 0.3]), 1000, seed=3)
    first = sim[:, :, 0]
    assert np.array_equal(first[:, 2], first[:, 3])  # past its start: frozen
    assert not np.array_equal(first[:, 0], first[:, 1])


def test_pca_vols_reproduce_return_covariance() -> None:
    rng = np.random.default_rng(4)
    L = rng.normal(0, 0.01, (4, 4))
    r = rng.standard_normal((20_000, 4)) @ L.T
    tenors = np.array([0.1, 0.2, 0.3, 0.4])
    cs = ClewlowStrickland.from_pca(pca(r, periods_per_year=252), tenors)
    implied = sum(np.outer(cs.vols[k], cs.vols[k]) for k in range(cs.vols.shape[0]))
    assert np.allclose(implied, np.cov(r, rowvar=False) * 252, rtol=1e-8, atol=1e-12)


def test_vol_function_shapes_validated() -> None:
    with pytest.raises(ValueError, match="vols"):
        ClewlowStrickland(tenors=np.array([0.0, 1.0]), vols=np.array([0.3, 0.3, 0.3]))
    with pytest.raises(ValueError, match="tenors"):
        ClewlowStrickland(tenors=np.array([1.0, 0.0]), vols=np.array([[0.3, 0.3]]))
