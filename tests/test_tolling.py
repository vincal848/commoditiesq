"""Tolling with start-up costs by LSMC (on/off plant on the inventory kernel).

Goals:
- with no start cost the optimal policy is "run whenever the spark spread is
  positive", so the LSMC value equals the expected sum of daily
  MWh x max(spread, 0), computed here on the engine's own simulated paths;
- start costs can only lower the value, monotonically, and never below zero for
  a plant that starts off;
- analytic engines refuse tollings with start costs (they would ignore them).
"""

from datetime import date, timedelta

import numpy as np
import pytest

from commoditiesq.pricing import Market, TollingAgreement
from commoditiesq.pricing.engines import LSMC, Kirk, MonteCarlo

ASOF = date(2026, 6, 1)
MARKET = Market(
    asof=ASOF, rate=0.04, forwards={"PJM": 45.0, "HH": 3.0}, vols={"PJM": 0.6, "HH": 0.5},
    correlations={("PJM", "HH"): 0.5},
)  # fmt: skip
DAYS = tuple(ASOF + timedelta(days=i) for i in range(1, 61))
ENGINE = LSMC(kappa=10.0, sigma=0.8, fuel_kappa=5.0, fuel_sigma=0.5, rho=0.5, n_paths=4000, seed=7)


def _toll(start_cost: float = 0.0) -> TollingAgreement:
    return TollingAgreement(
        "PJM", "HH", heat_rate=7.5, vom=3.0, capacity_mw=100.0, days=DAYS, start_cost=start_cost
    )


def test_no_start_cost_is_the_strip_of_daily_options_on_the_same_paths() -> None:
    toll = _toll()
    spread = ENGINE.spread_paths(toll, MARKET)  # $/MWh per day, (n_paths, n_days)
    df = np.array([MARKET.discount(MARKET.t(d)) for d in DAYS])
    strip = float((toll.mwh_per_day * np.maximum(spread, 0.0) @ df).mean())
    value, se = ENGINE.price_with_error(toll, MARKET)
    assert value == pytest.approx(strip, rel=1e-9)
    assert se > 0


def test_start_costs_lower_the_value_monotonically() -> None:
    values = [ENGINE.price(_toll(c), MARKET) for c in (0.0, 2_000.0, 10_000.0, 1e9)]
    assert values[0] > values[1] > values[2] >= values[3]
    assert values[3] == pytest.approx(0.0, abs=1e-6)  # never worth starting


def test_analytic_engines_refuse_start_costs() -> None:
    with pytest.raises(ValueError, match="start"):
        Kirk().price(_toll(5_000.0), MARKET)
    with pytest.raises(ValueError, match="start"):
        MonteCarlo(n_paths=1000).price(_toll(5_000.0), MARKET)
