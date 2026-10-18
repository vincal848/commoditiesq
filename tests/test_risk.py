"""Risk: scenario revaluation, VaR / ES, VaR backtesting and curve-factor exposure.

Goals:
- portfolios are (product, engine, quantity) positions valued through any engine;
- scenario PnL is exact full revaluation (a futures position gains q F (e^r - 1));
- for a linear book, Monte Carlo VaR agrees with delta-normal VaR; for a short
  straddle, full revaluation shows more risk than delta-normal (negative gamma);
- historical VaR / ES follow their definitions; ES >= VaR;
- Kupiec's test: LR is 0 when the breach rate equals alpha's tail, -2 n ln(1 - p)
  with no breaches, and p-values fall as breaches pile up;
- real CL returns: fat tails make historical 99% ES exceed the normal ES;
- curve-factor exposure predicts the PnL of a small factor move.
"""

import gzip
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.models import contract_returns, pca
from commoditiesq.pricing import EuropeanOption, Future, Market
from commoditiesq.pricing.engines import Black76
from commoditiesq.risk import (
    Position,
    delta_normal_var,
    factor_exposures,
    historical_var,
    kupiec,
    monte_carlo_var,
    portfolio_value,
    scenario_pnl,
    shocked,
)

FIXTURES = Path(__file__).parent / "fixtures"
ASOF = date(2026, 1, 2)
MARKET = Market(
    asof=ASOF, rate=0.04, forwards={"CL": 70.0, "NG": 3.5}, vols={"CL": 0.35, "NG": 0.6},
    correlations={("CL", "NG"): 0.3},
)  # fmt: skip
B76 = Black76()
BOOK = [Position(Future("CL"), B76, 10.0), Position(Future("NG"), B76, -2000.0)]


def test_portfolio_value_and_exact_scenarios() -> None:
    assert portfolio_value(BOOK, MARKET) == pytest.approx(10 * 70.0 - 2000 * 3.5)
    pnl = scenario_pnl(BOOK, MARKET, [{"CL": 0.1}, {"NG": -0.2}, {"CL": 0.1, "NG": -0.2}])
    cl, ng = 10 * 70.0 * math.expm1(0.1), -2000 * 3.5 * math.expm1(-0.2)
    assert pnl.tolist() == pytest.approx([cl, ng, cl + ng])


def test_shocks_move_whole_curves() -> None:
    from test_lsmc import MARKET as CURVE_MARKET

    moved = shocked(CURVE_MARKET, {"NG": 0.1})
    assert np.allclose(moved.curves["NG"].price, CURVE_MARKET.curves["NG"].price * math.exp(0.1))
    assert moved.forward("NG") == pytest.approx(CURVE_MARKET.forward("NG") * math.exp(0.1))


def _cov(daily_vol: dict[str, float], corr: float) -> tuple[list[str], np.ndarray]:
    names = list(daily_vol)
    s = np.array([daily_vol[n] for n in names])
    C = np.array([[1.0, corr], [corr, 1.0]])
    return names, np.outer(s, s) * C


def test_linear_book_monte_carlo_matches_delta_normal_for_small_moves() -> None:
    # Futures PnL is q F (e^r - 1), not linear in r: at realistic daily vols the
    # convexity adds a few percent to the tail. In the small-move limit the two agree.
    names, cov = _cov({"CL": 0.35 / math.sqrt(252) / 4, "NG": 0.6 / math.sqrt(252) / 4}, 0.3)
    mc = monte_carlo_var(BOOK, MARKET, names, cov, alpha=0.99, n_paths=200_000, seed=1)
    dn = delta_normal_var(BOOK, MARKET, names, cov, alpha=0.99)
    assert mc.var == pytest.approx(dn, rel=0.02)
    assert mc.es >= mc.var


def test_delta_normal_is_the_quadratic_form() -> None:
    # Comparable dollar legs and strong correlation, so the cross term matters.
    book = [Position(Future("CL"), B76, 50.0), Position(Future("NG"), B76, -1000.0)]
    names, cov = _cov({"CL": 0.02, "NG": 0.03}, 0.8)
    d = np.array([50.0 * 70.0, -1000.0 * 3.5])
    expected = 2.3263478740408408 * math.sqrt(d @ cov @ d)  # z at 99%
    assert delta_normal_var(book, MARKET, names, cov, alpha=0.99) == pytest.approx(expected, rel=1e-6)


def test_short_straddle_has_more_risk_than_delta_normal_shows() -> None:
    expiry = ASOF + timedelta(days=30)
    straddle = [
        Position(EuropeanOption("CL", 70.0, expiry, "call"), B76, -100.0),
        Position(EuropeanOption("CL", 70.0, expiry, "put"), B76, -100.0),
    ]
    names, cov = ["CL"], np.array([[(0.35 / math.sqrt(252)) ** 2]])
    full = monte_carlo_var(straddle, MARKET, names, cov, alpha=0.99, n_paths=100_000, seed=2)
    linear = delta_normal_var(straddle, MARKET, names, cov, alpha=0.99)
    assert full.var > 3 * linear  # at the money the delta is ~0, the gamma loss is not


def test_historical_var_follows_its_definition() -> None:
    rng = np.random.default_rng(3)
    returns = pl.DataFrame({"CL": rng.standard_t(4, 1000) * 0.02, "NG": rng.standard_t(4, 1000) * 0.03})
    res = historical_var(BOOK, MARKET, returns, alpha=0.99)
    pnl = 10 * 70.0 * np.expm1(returns["CL"].to_numpy()) - 2000 * 3.5 * np.expm1(returns["NG"].to_numpy())
    assert np.allclose(res.pnl, pnl)
    assert res.var == pytest.approx(-np.quantile(pnl, 0.01))
    assert res.es == pytest.approx(-pnl[pnl <= -res.var].mean())
    assert res.es >= res.var


def test_kupiec() -> None:
    lr0, _ = kupiec(breaches=0, n=250, alpha=0.99)
    assert lr0 == pytest.approx(-2 * 250 * math.log(0.99))
    lr_exact, p_exact = kupiec(breaches=5, n=500, alpha=0.99)
    assert lr_exact == pytest.approx(0.0, abs=1e-12)
    assert p_exact == pytest.approx(1.0)
    # 10 breaches in 250 days at 99%: LR = -2 [240 ln .99 + 10 ln .01 - 240 ln .96 - 10 ln .04].
    lr10, p10 = kupiec(breaches=10, n=250, alpha=0.99)
    assert lr10 == pytest.approx(12.956, abs=1e-3)
    assert p10 == pytest.approx(3.19e-4, rel=0.02)  # chi-square with one degree of freedom
    ps = [kupiec(b, 250, 0.99)[1] for b in (3, 6, 10)]
    assert ps[0] > ps[1] > ps[2]
    assert ps[2] < 0.01  # 10 breaches in 250 days at 99%: reject


def _cl_returns() -> pl.DataFrame:
    raw = {
        f"CL{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES['CL'][n - 1]}.xls.gz").read_bytes())
        for n in (1, 2, 3, 4)
    }
    fut = fetcher("futures_settlements", "eia").transform(
        raw, FuturesQuery(date(2015, 1, 1), date(2024, 4, 5), ("CL",), 4)
    )
    _, r = contract_returns(fut, "CL")
    r = r[np.all(np.isfinite(r), axis=1)]
    return pl.DataFrame({f"c{i + 1}": r[:, i] for i in range(4)})


def test_crude_tails_are_fatter_than_normal() -> None:
    returns = _cl_returns().select(pl.col("c1").alias("CL"))
    book = [Position(Future("CL"), B76, 10.0)]
    hist = historical_var(book, MARKET, returns, alpha=0.99)
    sd = float(returns["CL"].std())  # type: ignore[arg-type]
    normal = monte_carlo_var(book, MARKET, ["CL"], np.array([[sd * sd]]), alpha=0.99, n_paths=200_000, seed=4)
    assert hist.es > 1.1 * normal.es


def test_factor_exposure_predicts_a_small_factor_move() -> None:
    returns = _cl_returns()
    res = pca(returns.to_numpy(), periods_per_year=1)
    tenors = ["c1", "c2", "c3", "c4"]
    forwards = {"c1": 70.0, "c2": 70.5, "c3": 70.8, "c4": 71.0}
    market = Market(asof=ASOF, rate=0.04, forwards=forwards, vols=dict.fromkeys(tenors, 0.3))
    book = [Position(Future(t), B76, q) for t, q in zip(tenors, [5.0, -3.0, 2.0, -1.0], strict=True)]
    exposure = factor_exposures(book, market, tenors, res.loadings)
    f = np.array([0.001, -0.0005, 0.0, 0.0])  # small level and slope moves
    shock = dict(zip(tenors, res.loadings @ f, strict=True))
    actual = scenario_pnl(book, market, [shock])[0]
    assert exposure @ f == pytest.approx(actual, rel=1e-3)


def test_a_position_without_a_risk_factor_is_an_error() -> None:
    """The book holds NG. Returns, names or covariances without NG used to give NG a zero
    shock in every scenario, so its risk vanished from the VaR silently."""
    cl_only = pl.DataFrame({"CL": [0.01, -0.02, 0.005]})
    with pytest.raises(ValueError, match="NG"):
        historical_var(BOOK, MARKET, cl_only)
    with pytest.raises(ValueError, match="NG"):
        monte_carlo_var(BOOK, MARKET, ["CL"], np.array([[0.02**2]]))
    with pytest.raises(ValueError, match="NG"):
        delta_normal_var(BOOK, MARKET, ["CL"], np.array([[0.02**2]]))
    with pytest.raises(ValueError, match="missing"):
        historical_var(BOOK, MARKET, pl.DataFrame({"CL": [0.01, -0.02], "NG": [0.03, None]}))
    names, cov = _cov({"CL": 0.02, "NG": 0.03}, 0.3)
    with pytest.raises(ValueError, match="match names"):
        monte_carlo_var(BOOK, MARKET, names, cov[:1, :1])
