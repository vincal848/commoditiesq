"""Freight and LNG.

Goals:
- an FFA fixes on every Baltic publication day of its month (UK business days) and values as
  the swap it is; strips are one FFA per month;
- the shipping arithmetic matches hand calculations (Worldscale, voyage cost, TCE, days at sea,
  arbitrage, LNG cost per MMBtu, netback, FOB cost);
- the cargo option equals a direct simulation of lift-or-cancel (Kirk's accuracy, about 1%),
  is at least its discounted intrinsic value, and vanishes deep out of the money;
- an FFA goes through counterparty exposure like any swap.
"""

import math
from datetime import date

import numpy as np
import pytest

from commoditiesq.credit import NettingSet, grid, simulate_exposure
from commoditiesq.freight import (
    arbitrage,
    cargo_option,
    ffa,
    ffa_strip,
    netback,
    shipping_cost_per_mmbtu,
    time_charter_equivalent,
    us_fob_cost,
    voyage_cost,
    voyage_days,
    worldscale_to_usd_per_tonne,
)
from commoditiesq.pricing import CommoditySwap, Market
from commoditiesq.pricing.engines import SwapValue
from commoditiesq.risk.var import Position


def test_ffa_fixes_on_publication_days() -> None:
    aug = ffa("BCI5TC", 2024, 8, 18_000.0)
    assert isinstance(aug, CommoditySwap)
    assert date(2024, 8, 26) not in aug.fixings  # UK summer bank holiday
    assert len(aug.fixings) == 21
    assert aug.pays_on == date(2024, 8, 30)
    m = Market(asof=date(2024, 6, 3), rate=0.05, forwards={"BCI5TC": 20_000.0})
    T = (date(2024, 8, 30) - date(2024, 6, 3)).days / 365
    assert SwapValue().price(aug, m) == pytest.approx(math.exp(-0.05 * T) * 2_000.0)
    q4 = ffa_strip("BCI5TC", [(2024, 10), (2024, 11), (2024, 12)], 19_000.0)
    assert [s.fixings[0].month for s in q4] == [10, 11, 12]


def test_shipping_arithmetic() -> None:
    assert worldscale_to_usd_per_tonne(50.0, 20.0) == pytest.approx(10.0)
    assert voyage_cost(15_000.0, 30.0, 600.0, 550.0, 80_000.0, 0.0) == pytest.approx(
        450_000 + 330_000 + 80_000
    )
    # A voyage paying 25 $/t on 170,000 t over 50 days with 1.1m of costs earns 63,000 $/day.
    assert time_charter_equivalent(25.0, 170_000.0, 50.0, 1_100_000.0) == pytest.approx(63_000.0)
    assert voyage_days(4_896.0, 17.0, 2.0) == pytest.approx(14.0)
    assert arbitrage(origin=70.0, destination=74.0, freight=3.0, loss=0.005, other=0.2) == pytest.approx(
        74 * 0.995 - 73.2
    )
    with pytest.raises(ValueError, match="loss"):
        arbitrage(70.0, 74.0, 3.0, loss=1.0)


def test_lng_arithmetic() -> None:
    # 3.6 TBtu cargo, 40-day round trip at $80,000/day, 0.1%/day boil-off on the 20 laden days.
    cost = shipping_cost_per_mmbtu(80_000.0, 40.0, 3.6e6, boil_off_per_day=0.001, canal_cost=400_000.0)
    assert cost == pytest.approx((3_200_000 + 400_000) / (3.6e6 * 0.98))
    assert netback(10.0, 1.0, 0.4, loss=0.02) == pytest.approx(9.8 - 1.4)
    assert us_fob_cost(3.0, fee=2.5) == pytest.approx(5.95)


def _market() -> Market:
    return Market(asof=date(2024, 4, 5), rate=0.05, forwards={"TFMN24": 10.0, "NGM24": 2.0},
                  vols={"TFMN24": 0.6, "NGM24": 0.5}, correlations={("TFMN24", "NGM24"): 0.3})  # fmt: skip


def test_cargo_option_matches_simulation() -> None:
    m = _market()
    notice = date(2024, 5, 1)
    opt = cargo_option("TFMN24", "NGM24", notice, shipping=1.5, regas=0.4, loss=0.02)
    value = opt.price(m)
    # Lift-or-cancel simulated directly: terminal lognormals at the notice date.
    T = (notice - m.asof).days / 365
    rng = np.random.default_rng(0)
    z1 = rng.standard_normal(1_000_000)
    z2 = 0.3 * z1 + math.sqrt(1 - 0.09) * rng.standard_normal(1_000_000)
    des = 10.0 * np.exp(0.6 * math.sqrt(T) * z1 - 0.18 * T)
    hh = 2.0 * np.exp(0.5 * math.sqrt(T) * z2 - 0.125 * T)
    payoff = np.maximum(0.98 * des - 1.9 - 1.15 * hh, 0.0)
    mc = math.exp(-0.05 * T) * payoff.mean()
    assert value == pytest.approx(mc, rel=0.01)
    intrinsic = math.exp(-0.05 * T) * max(0.98 * 10.0 - 1.9 - 1.15 * 2.0, 0.0)
    assert value >= intrinsic
    far = cargo_option("TFMN24", "NGM24", notice, shipping=20.0)
    assert far.price(m) < 1e-6


def test_ffa_exposure() -> None:
    asof = date(2024, 6, 3)
    m = Market(asof=asof, rate=0.05, forwards={"BCI5TC": 20_000.0}, vols={"BCI5TC": 0.7})
    pos = Position(ffa("BCI5TC", 2024, 12, 20_000.0), SwapValue(), 30.0)  # 30 days of hire
    p = simulate_exposure(
        NettingSet("owner", [pos]), m, grid(asof, date(2024, 11, 29), 30), n_paths=500, seed=1
    )
    assert p.ee[0] == pytest.approx(0.0, abs=1e-6)
    assert p.ee[-1] > p.ee[1] > 0
