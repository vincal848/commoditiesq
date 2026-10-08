"""Fundamentals: storage vs its 5-year range, convenience yield, weather-driven demand, merit order.

Goals:
- five_year_stats compares each week to the same ISO week of each of the
  previous 5 years (EIA's convention), and needs all 5 years; the spring-2024 gas surplus shows;
- implied convenience yield inverts the cost-of-carry relation exactly;
- theory of storage on real data: a gas storage surplus vs the 5-year
  average goes with a wider (contango) front spread, deseasonalized;
- DemandModel (degree days + weekday + holiday) recovers known coefficients
  and explains real NYISO daily load far better than weekday averages;
- SupplyStack clears load against a merit order: hand-checked prices,
  fuel switching, carbon cost, scarcity; on real July 2024 NYISO hours a
  stylized fleet (set from published capacities, not fitted) tracks the
  day-ahead energy price.
"""

import gzip
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.curves import ForwardCurve
from commoditiesq.data.datasets import FuturesQuery, InventoryQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES, INVENTORY_SERIES
from commoditiesq.fundamentals import (
    DemandModel,
    SupplyStack,
    Unit,
    five_year_stats,
    implied_convenience_yield,
    spread_convenience_yield,
    weekly_change,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _gz(name: str) -> bytes:
    return gzip.decompress((FIXTURES / name).read_bytes())


def _storage(start: date, end: date) -> pl.DataFrame:
    f = fetcher("inventories", "eia")
    raw = {"working_gas_lower48": _gz(f"eia_{INVENTORY_SERIES['working_gas_lower48'].file}.xls.gz")}
    return validate(f.transform(raw, InventoryQuery(start, end, ("working_gas_lower48",))), "inventories")


# --- storage -------------------------------------------------------------------------------------


def _weekly(values: list[float], start: date = date(2010, 1, 1)) -> pl.DataFrame:
    return pl.DataFrame(
        {"period_end": [start + timedelta(weeks=i) for i in range(len(values))], "value": values},
        schema={"period_end": pl.Date, "value": pl.Float64},
    )


def test_five_year_stats_same_week_previous_years() -> None:
    # value = week number. For this date (ISO week 52 of 2015) the same ISO week
    # k years back is exactly 52 k weeks earlier.
    df = five_year_stats(_weekly([float(i) for i in range(52 * 7)]))
    row = df.filter(pl.col("period_end") == date(2010, 1, 1) + timedelta(weeks=52 * 6)).row(0, named=True)
    back = [52 * 6 - 52 * k for k in range(1, 6)]
    assert row["avg_5y"] == pytest.approx(sum(back) / 5)
    assert row["min_5y"] == min(back)
    assert row["max_5y"] == max(back)
    assert row["vs_5y"] == pytest.approx(52 * 6 - sum(back) / 5)
    assert row["vs_5y_pct"] == pytest.approx(row["vs_5y"] / row["avg_5y"])
    assert row["n_years"] == 5
    # Fewer than 5 prior years: no 5-year statistics.
    early = df.filter(pl.col("period_end") < date(2010, 1, 1) + timedelta(weeks=52 * 5))
    assert early["avg_5y"].null_count() == early.height


def test_iso_week_53_compares_with_week_52() -> None:
    # 1 Jan 2021 is ISO week 53 of 2020; of the 5 previous years only 2015 has a week 53.
    df = five_year_stats(_weekly([1.0] * 52 * 13, start=date(2009, 1, 2)))
    row = df.filter(pl.col("period_end") == date(2021, 1, 1)).row(0, named=True)
    assert row["n_years"] == 5
    assert row["avg_5y"] == 1.0


def test_five_year_stats_groups_series() -> None:
    a = _weekly([1.0] * 52 * 6).with_columns(pl.lit("a").alias("series"))
    b = _weekly([2.0] * 52 * 6).with_columns(pl.lit("b").alias("series"))
    df = five_year_stats(pl.concat([a, b])).drop_nulls("avg_5y")
    assert set(zip(df["series"], df["avg_5y"], strict=True)) == {("a", 1.0), ("b", 2.0)}


def test_spring_2024_gas_storage_surplus() -> None:
    stats = five_year_stats(_storage(date(2015, 1, 1), date(2026, 10, 2)))
    end_march = stats.filter(pl.col("period_end") == date(2024, 3, 29)).row(0, named=True)
    assert end_march["vs_5y_pct"] > 0.2  # the mild 2023-24 winter left a record surplus
    assert (stats.drop_nulls("vs_5y_pct")["vs_5y_pct"].abs() < 0.6).all()


def test_weekly_change() -> None:
    df = weekly_change(_weekly([10.0, 13.0, 11.0]))
    assert df["change"].to_list() == [None, 3.0, -2.0]


# --- convenience yield ---------------------------------------------------------------------------


def _carry_curve(spot: float, r: float, u: float, y: float, asof: date) -> ForwardCurve:
    starts = [date(2026, m, 1) for m in range(2, 8)]
    ends = [date(2026, m + 1, 1) - timedelta(days=1) for m in range(2, 8)]
    T = np.array([(s - asof).days / 365 for s in starts])
    return ForwardCurve(
        asof,
        tuple(f"M{m}" for m in range(2, 8)),
        np.array(starts, dtype="datetime64[D]"),
        np.array(ends, dtype="datetime64[D]"),
        spot * np.exp((r + u - y) * T),
        "USD/MMBtu",
    )


def test_implied_convenience_yield_inverts_cost_of_carry() -> None:
    curve = _carry_curve(3.0, r=0.04, u=0.02, y=0.15, asof=date(2026, 1, 15))
    cy = implied_convenience_yield(curve, spot=3.0, rate=0.04, storage_cost=0.02)
    assert np.allclose(cy["convenience_yield"].to_numpy(), 0.15, atol=1e-12)
    pair = spread_convenience_yield(curve, rate=0.04, storage_cost=0.02)
    assert pair.height == 5
    assert np.allclose(pair["convenience_yield"].to_numpy(), 0.15, atol=1e-12)


def test_contango_means_low_convenience_yield() -> None:
    contango = _carry_curve(3.0, r=0.04, u=0.0, y=-0.30, asof=date(2026, 1, 15))
    assert (spread_convenience_yield(contango, rate=0.04)["convenience_yield"] < 0.04).all()


def test_theory_of_storage_on_natural_gas() -> None:
    """Working (1949): when storage is plentiful the convenience yield is low, so the
    front spread ln(F2/F1) is wider. Deseasonalized by delivery month, a storage
    surplus (vs the 5-year average) should come with a wider spread."""
    f = fetcher("futures_settlements", "eia")
    raw = {f"NG{n}": _gz(f"eia_{FUTURES_SERIES['NG'][n - 1]}.xls.gz") for n in (1, 2)}
    fut = f.transform(raw, FuturesQuery(date(2015, 1, 1), date(2024, 4, 5), ("NG",), 2))
    wide = (
        fut.with_columns(pl.col("delivery_start").rank("dense").over("trade_date").alias("n"))
        .pivot(on="n", index="trade_date", values="settle")
        .rename({"1": "f1", "2": "f2"})
        .with_columns((pl.col("f2") / pl.col("f1")).log().alias("spread"))
    )
    front_month = fut.group_by("trade_date").agg(pl.col("delivery_start").min().dt.month().alias("month"))
    wide = wide.join(front_month, on="trade_date").with_columns(
        (pl.col("spread") - pl.col("spread").mean().over("month")).alias("spread_anom")
    )
    stats = five_year_stats(_storage(date(2010, 1, 1), date(2024, 4, 5))).drop_nulls("vs_5y_pct")
    joined = (
        stats.sort("period_end")
        .join_asof(wide.sort("trade_date"), left_on="period_end", right_on="trade_date", strategy="backward")
        .drop_nulls("spread_anom")
    )
    r = float(np.corrcoef(joined["vs_5y_pct"], joined["spread_anom"])[0, 1])
    n = joined.height
    t = r * math.sqrt((n - 2) / (1 - r * r))
    assert n > 300
    assert t > 3, (r, n)


# --- demand --------------------------------------------------------------------------------------


def _synthetic_days(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [date(2023, 1, 2) + timedelta(days=i) for i in range(n)]
    hdd = np.clip(25 * np.cos(2 * np.pi * np.arange(n) / 365) + rng.normal(0, 4, n), 0, None)
    cdd = np.clip(-15 * np.cos(2 * np.pi * np.arange(n) / 365) + rng.normal(0, 3, n), 0, None)
    weekday = np.array([d.weekday() for d in dates])
    load = 15000 + 80 * hdd + 300 * cdd - 1500 * (weekday >= 5) + rng.normal(0, 50, n)
    return pl.DataFrame({"date": dates, "load_mw": load, "hdd": hdd, "cdd": cdd})


def test_demand_model_recovers_coefficients() -> None:
    m = DemandModel.fit(_synthetic_days(1000, seed=1))
    assert m.coef["hdd"] == pytest.approx(80, abs=3)
    assert m.coef["cdd"] == pytest.approx(300, abs=5)
    assert m.coef["saturday"] == pytest.approx(-1500, abs=30)
    assert m.r2 > 0.99
    assert m.predict(_synthetic_days(10, seed=2)).shape == (10,)


def test_demand_model_on_nyiso_load() -> None:
    days = pl.read_csv(FIXTURES / "nyiso_daily_load_weather.csv", try_parse_dates=True)
    m = DemandModel.fit(days)
    assert m.coef["cdd"] > 0  # air conditioning
    assert m.coef["hdd"] > 0  # some electric heating
    assert m.r2 > 0.75
    # Naive benchmark: the average load for each weekday.
    by_weekday = days.with_columns(pl.col("date").dt.weekday().alias("wd")).with_columns(
        pl.col("load_mw").mean().over("wd").alias("bench")
    )
    resid = by_weekday["load_mw"] - by_weekday["bench"]
    r2_bench = 1 - float((resid**2).sum()) / float(((days["load_mw"] - days["load_mw"].mean()) ** 2).sum())
    assert m.r2 > r2_bench + 0.4


# --- supply stack --------------------------------------------------------------------------------

TOY = SupplyStack(
    [
        Unit("hydro", 100, heat_rate=0.0, fuel="water", vom=5.0),
        Unit("gas_cc", 50, heat_rate=10.0, fuel="gas", vom=0.0, emission_rate=0.4),
        Unit("oil_ct", 30, heat_rate=12.0, fuel="oil", vom=1.0, emission_rate=0.8),
    ],
    price_cap=1000.0,
)
FUELS = {"water": 0.0, "gas": 3.0, "oil": 15.0}


def test_stack_hand_checked_prices() -> None:
    res = TOY.clear(np.array([50.0, 100.0, 120.0, 180.0, 200.0]), FUELS)
    assert res.price.tolist() == [5.0, 5.0, 30.0, 181.0, 1000.0]
    assert res.marginal.tolist() == ["hydro", "hydro", "gas_cc", "oil_ct", ""]
    assert res.unserved_mw.tolist() == [0.0, 0.0, 0.0, 0.0, 20.0]


def test_expensive_gas_switches_the_merit_order() -> None:
    res = TOY.clear(np.array([120.0, 120.0]), {**FUELS, "gas": np.array([3.0, 20.0])})
    assert res.marginal.tolist() == ["gas_cc", "oil_ct"]  # at $20 gas the CC costs 200 > oil's 181
    assert res.price.tolist() == [30.0, 181.0]


def test_carbon_price_adds_emissions_cost() -> None:
    res = TOY.clear(np.array([120.0]), FUELS, carbon_price=50.0)
    assert res.price.tolist() == [30.0 + 0.4 * 50.0]


def test_ties_break_by_unit_order() -> None:
    twins = SupplyStack([Unit("a", 10, 1.0, "gas", 0.0), Unit("b", 10, 1.0, "gas", 0.0)])
    assert twins.clear(np.array([5.0, 15.0]), {"gas": 3.0}).marginal.tolist() == ["a", "b"]


def test_stack_validation() -> None:
    with pytest.raises(ValueError, match="capacity"):
        Unit("x", -1, 1.0, "gas", 0.0)
    with pytest.raises(KeyError, match="no price for fuel"):
        TOY.clear(np.array([10.0]), {"gas": 3.0})


# Stylized NYISO summer fleet, set from published capacities and typical heat rates
# (NYISO Gold Book scale), not fitted to prices.
NYISO_FLEET = SupplyStack(
    [
        Unit("hydro", 3000, 0.0, "water", 0.0),
        Unit("wind", 600, 0.0, "water", 0.0),
        Unit("nuclear", 3300, 10.4, "uranium", 2.0),
        Unit("gas_cc_efficient", 4000, 6.9, "gas", 3.0),
        Unit("gas_cc", 5000, 7.5, "gas", 3.0),
        Unit("gas_steam", 7500, 10.5, "gas", 4.5),
        Unit("gas_ct", 4500, 12.0, "gas", 6.0),
        Unit("oil_ct", 1500, 13.5, "oil", 8.0),
    ]
)


def test_stylized_nyiso_stack_tracks_day_ahead_prices() -> None:
    hours = pl.read_csv(FIXTURES / "nyiso_hourly_2024_07.csv")
    fuels: dict[str, float | npt.NDArray[np.float64]] = {
        "water": 0.0,
        "uranium": 0.65,
        "gas": hours["henry_hub"].to_numpy(),
        "oil": 17.0,
    }
    res = NYISO_FLEET.clear(hours["load_mw"].to_numpy(), fuels)
    actual = hours["da_energy"].to_numpy()
    assert np.corrcoef(res.price, actual)[0, 1] > 0.5
    assert res.unserved_mw.max() == 0.0
