"""Power valuation: battery dispatch, FTR burn, capture prices, capacity revenue.

Goals:
- battery: hand cases (a perfect battery buys low and sells high; losses shrink what it
  delivers); flat prices or spreads below the round-trip loss earn nothing (null); the LP
  equals brute force over every charge/discharge sequence on a small case; the cycle cap and the
  end-state constraint bind; daily optimization never beats the whole horizon;
- FTR: the obligation is the hourly congestion difference summed over the block, the option its
  positive part, on the real NYISO day-ahead file shape;
- capture: a flat profile captures the baseload price; a solar profile producing in cheap hours
  captures less (rate below 1).
"""

import itertools
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import PowerLmpQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.instruments.power import ATC_7X24, PEAK_5X16
from commoditiesq.power import (
    Battery,
    capacity_revenue,
    capture_prices,
    dispatch,
    ftr_burn,
    ftr_value,
    value_by_day,
)

FIXTURES = Path(__file__).parent / "fixtures"
PERFECT = {"charge_efficiency": 1.0, "discharge_efficiency": 1.0}


def test_hand_cases() -> None:
    assert dispatch([10.0, 100.0], Battery(1.0, 1.0, **PERFECT)).value == pytest.approx(90.0)
    lossy = dispatch([10.0, 100.0], Battery(1.0, 1.0, 0.9, 0.9))
    # One MWh charged stores 0.9; 0.81 comes out: 100 x 0.81 - 10.
    assert lossy.value == pytest.approx(71.0)
    assert lossy.schedule["soc_mwh"].to_list()[-1] == pytest.approx(0.0, abs=1e-9)


def test_nothing_to_earn() -> None:
    assert dispatch([40.0] * 24, Battery(1.0, 4.0, 0.9, 0.9)).value == pytest.approx(0.0, abs=1e-9)
    # A 10% spread is less than the 19% round-trip loss.
    assert dispatch([50.0, 55.0] * 6, Battery(1.0, 2.0, 0.9, 0.9)).value == pytest.approx(0.0, abs=1e-9)
    # Degradation above the spread stops cycling too.
    assert dispatch([10.0, 30.0], Battery(1.0, 1.0, degradation_cost=25.0, **PERFECT)).value == pytest.approx(
        0.0, abs=1e-9
    )


def test_lp_equals_brute_force() -> None:
    rng = np.random.default_rng(0)
    prices = rng.uniform(-20, 120, 8)
    b = Battery(1.0, 2.0, **PERFECT)
    best = -np.inf
    for moves in itertools.product((-1, 0, 1), repeat=8):  # +1 discharge, -1 charge
        soc = np.cumsum(-np.array(moves))
        if soc.min() < 0 or soc.max() > 2 or soc[-1] != 0:
            continue
        best = max(best, float(np.dot(prices, moves)))
    assert dispatch(prices, b).value == pytest.approx(best, abs=1e-6)


def test_constraints_bind() -> None:
    prices = [0.0, 100.0] * 12  # twelve cycles on offer in a day
    free = dispatch(prices, Battery(1.0, 1.0, **PERFECT)).value
    capped = dispatch(prices, Battery(1.0, 1.0, cycles_per_day=2.0, **PERFECT))
    assert free == pytest.approx(1200.0)
    assert capped.value == pytest.approx(200.0)
    assert capped.schedule["discharge_mw"].sum() == pytest.approx(2.0)
    full = Battery(1.0, 1.0, initial_soc=1.0, final_soc=0.0, **PERFECT)
    assert dispatch([50.0], full).value == pytest.approx(50.0)  # it may sell what it starts with
    with pytest.raises(ValueError, match="final_soc"):
        dispatch([50.0], Battery(1.0, 1.0, final_soc=2.0))


def test_daily_never_beats_the_horizon() -> None:
    rng = np.random.default_rng(1)
    hours = [datetime(2024, 7, 1, tzinfo=UTC) + timedelta(hours=k) for k in range(72)]
    prices = 50 + 30 * np.sin(np.arange(72) * 2 * np.pi / 24) + rng.normal(0, 10, 72)
    prices[20:30] += 150  # a spike that rewards carrying charge across midnight
    frame = pl.DataFrame({"ts": hours, "price": prices})
    b = Battery(1.0, 4.0, 0.92, 0.92, initial_soc=2.0)
    daily = value_by_day(frame, b)["value"].sum()
    whole = dispatch(prices, b).value
    assert daily <= whole + 1e-9
    assert daily > 0


def _nyiso() -> pl.DataFrame:
    f = fetcher("power_lmp", "gridstatus")
    q = PowerLmpQuery(date(2026, 9, 15), date(2026, 9, 15), "NYISO", "DA", ())
    return validate(f.transform({"lmp": (FIXTURES / "gridstatus_nyiso_da.csv").read_bytes()}, q), "power_lmp")


def test_ftr_on_the_nyiso_day_ahead_file() -> None:
    lmp = _nyiso()
    burn = ftr_burn(lmp, "CAPITL", "N.Y.C.", ATC_7X24, "America/New_York")
    wide = lmp.pivot(on="node", index="ts_utc", values="congestion")
    hand = float((wide["N.Y.C."] - wide["CAPITL"]).sum())
    assert burn["hours"][0] == 24
    assert burn["payoff"][0] == pytest.approx(hand)
    option = ftr_burn(lmp, "CAPITL", "N.Y.C.", ATC_7X24, "America/New_York", kind="option")
    assert option["payoff"][0] == pytest.approx(
        float((wide["N.Y.C."] - wide["CAPITL"]).clip(lower_bound=0).sum())
    )
    assert option["payoff"][0] >= burn["payoff"][0]
    peak = ftr_burn(lmp, "CAPITL", "N.Y.C.", PEAK_5X16, "America/New_York")  # 15 Sep 2026 is a Tuesday
    assert peak["hours"][0] == 16
    with pytest.raises(ValueError, match="no day-ahead"):
        ftr_burn(lmp, "CAPITL", "WEST", ATC_7X24, "America/New_York")


def test_ftr_value_stats() -> None:
    burn = pl.DataFrame(
        {"month": [date(2023, m, 1) for m in range(1, 13)], "payoff": [float(m) for m in range(1, 13)]}
    )
    v = ftr_value(burn, months=[6, 7, 8])
    assert v["mean"] == pytest.approx(7.0)
    assert v["months"] == 3


def test_capture_prices() -> None:
    hours = [datetime(2024, 6, 1, tzinfo=UTC) + timedelta(hours=k) for k in range(24 * 30)]
    h = np.array([t.hour for t in hours])
    price = np.where((h >= 10) & (h < 16), 20.0, 60.0)  # cheap midday: solar cannibalization
    solar = np.where((h >= 7) & (h < 19), np.sin((h - 7) / 12 * np.pi), 0.0)
    frame = pl.DataFrame({"ts": hours, "price": price, "flat": np.ones(len(hours)), "solar": solar})
    flat = capture_prices(frame, generation="flat").row(0, named=True)
    assert flat["capture_rate"] == pytest.approx(1.0)
    sun = capture_prices(frame, generation="solar").row(0, named=True)
    assert sun["capture_rate"] < 0.7
    assert sun["capture"] == pytest.approx(float((solar * price).sum() / solar.sum()))


def test_capacity_revenue() -> None:
    # 100 MW at 80% accreditation, $270/MW-day for a 365-day delivery year.
    assert capacity_revenue(100.0, 270.0, date(2025, 6, 1), date(2026, 5, 31), 0.8) == pytest.approx(
        80 * 270 * 365
    )
