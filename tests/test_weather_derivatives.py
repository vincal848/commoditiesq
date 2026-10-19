"""Weather derivatives: indices, payoffs, burn analysis, the temperature model.

Goals:
- the index follows CME's definition day by day, and a missing day raises instead of
  understating it;
- periods move between years keeping whole months (February in a leap year);
- option payoffs: call, put, cap, $20 a point;
- burn analysis replays the period in each year, and detrending moves a warming record to the
  contract's year;
- the model fit recovers known parameters from a simulated record (power) and finds no
  persistence in independent days (null);
- the closed-form expected index equals the simulated mean, and observed days count exactly.
"""

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from commoditiesq.weather import (
    CME_US_TICK,
    TemperatureModel,
    WeatherFuture,
    WeatherIndex,
    WeatherOption,
    burn,
    burn_price,
    monthly,
    strip,
)

TRUTH = TemperatureModel(
    55.0, 0.05, -2.0, -20.0, 0.7, tuple(6.0 + 2.0 * math.cos(2 * math.pi * m / 12) for m in range(12))
)


def _record(model: TemperatureModel, start: date, end: date, seed: int) -> pl.DataFrame:
    days = [start + timedelta(days=k) for k in range((end - start).days + 1)]
    rng = np.random.default_rng(seed)
    mean = model.mean(days)
    x, temps = 0.0, []
    for d, m in zip(days, mean, strict=True):
        x = model.phi * x + model.sigma[d.month - 1] * rng.standard_normal()
        temps.append(m + x)
    return pl.DataFrame({"date": days, "tavg": temps})


def test_index_matches_the_cme_definition() -> None:
    days = [date(2025, 1, d) for d in range(1, 32)]
    temps = [30.0 + d for d in range(31)]  # 30 .. 60 F, all below 65
    daily = pl.DataFrame({"date": days, "tavg": temps})
    jan = monthly("HDD", 2025, 1)
    assert jan.value(daily) == pytest.approx(sum(65 - t for t in temps))
    assert monthly("CDD", 2025, 1).value(daily) == 0.0
    cat = WeatherIndex("CAT", date(2025, 1, 1), date(2025, 1, 31), unit="C")
    assert cat.value(daily) == pytest.approx(sum(temps))
    eu = WeatherIndex("HDD", date(2025, 1, 1), date(2025, 1, 2), base=18.0, unit="C")
    assert eu.value(pl.DataFrame({"date": days[:2], "tavg": [20.0, 10.0]})) == 8.0
    with pytest.raises(ValueError, match="1 days of the index period"):
        jan.value(daily.filter(pl.col("date") != date(2025, 1, 15)))


def test_periods_move_between_years() -> None:
    feb = monthly("HDD", 2023, 2)
    assert feb.shifted(2024).end == date(2024, 2, 29)
    assert monthly("HDD", 2024, 2).shifted(2023).end == date(2023, 2, 28)
    season = strip("HDD", (2024, 11), (2025, 3))
    assert (season.start, season.end) == (date(2024, 11, 1), date(2025, 3, 31))
    moved = season.shifted(2019)
    assert (moved.start, moved.end) == (date(2019, 11, 1), date(2020, 3, 31))
    assert len(moved.days) == 152  # 2020 is a leap year


def test_payoffs() -> None:
    jan = monthly("HDD", 2025, 1)
    call = WeatherOption(jan, 900.0, "call")
    put = WeatherOption(jan, 900.0, "put", cap=1000.0)
    assert call.payoff([950.0, 850.0]).tolist() == [50 * CME_US_TICK, 0.0]
    assert put.payoff([850.0, 700.0]).tolist() == [1000.0, 1000.0]  # 50 points = $1,000, capped
    assert WeatherFuture(jan).payoff([800.0]).tolist() == [16_000.0]
    with pytest.raises(ValueError, match="cap"):
        WeatherOption(jan, 900.0, cap=0.0)


def test_burn_replays_each_year_and_detrends() -> None:
    # A warming record: 40 F rising 0.5 F a year, smoothly, and no noise.
    days = [date(2010, 1, 1) + timedelta(days=k) for k in range(365 * 15 + 4)]
    temps = [40.0 + 0.5 * (d - date(2000, 1, 1)).days / 365.25 - 5.0 for d in days]
    daily = pl.DataFrame({"date": days, "tavg": temps})
    jan = WeatherFuture(monthly("HDD", 2025, 1))
    plain = burn(jan, daily, range(2010, 2025))
    hand = [sum(65 - t for d, t in zip(days, temps, strict=True) if (d.year, d.month) == (y, 1))
            for y in range(2010, 2025)]  # fmt: skip
    assert plain["index"].to_list() == pytest.approx(hand)
    # Detrended to 2025, every January looks alike, at the level the trend gives 2025.
    trend = burn(jan, daily, range(2010, 2025), detrend=True)["index"].to_numpy()
    assert trend.std() < 0.05
    assert trend.mean() == pytest.approx(hand[0] - 31 * 0.5 * 15, abs=0.2)
    price = burn_price(jan, daily, range(2010, 2025), asof=date(2024, 12, 1), rate=0.05)
    assert price == pytest.approx(float(np.mean(plain["payoff"].to_numpy())) * math.exp(-0.05 * 61 / 365))


def test_fit_recovers_the_model_and_finds_no_persistence_in_noise() -> None:
    rec = _record(TRUTH, date(2000, 1, 1), date(2019, 12, 31), seed=3)
    fit = TemperatureModel.fit(rec)
    assert fit.phi == pytest.approx(0.7, abs=0.02)
    assert fit.b == pytest.approx(0.05, abs=0.06)
    assert math.hypot(fit.c1, fit.c2) == pytest.approx(math.hypot(-2.0, -20.0), abs=0.5)
    # About 620 innovations a month over 20 years: three standard errors of a std.
    se = np.array(TRUTH.sigma) / math.sqrt(2 * 620)
    assert np.all(np.abs(np.array(fit.sigma) - np.array(TRUTH.sigma)) < 3 * se)
    iid = replace_phi(TRUTH, 0.0)
    assert abs(TemperatureModel.fit(_record(iid, date(2000, 1, 1), date(2009, 12, 31), seed=4)).phi) < 0.03
    with pytest.raises(ValueError, match="two years"):
        TemperatureModel.fit(rec.head(400))


def replace_phi(m: TemperatureModel, phi: float) -> TemperatureModel:
    return TemperatureModel(m.a, m.b, m.c1, m.c2, phi, m.sigma)


def test_expected_index_is_exact_and_observed_days_count() -> None:
    asof = date(2025, 1, 10)
    rec = _record(TRUTH, date(2024, 1, 1), asof, seed=5)
    jan = monthly("HDD", 2025, 1)
    exact = TRUTH.expected_index(jan, rec, asof)
    sims = TRUTH.index_paths(jan, rec, asof, n=40_000, seed=6)
    assert sims.mean() == pytest.approx(exact, abs=4 * sims.std() / math.sqrt(sims.size))
    # Days already observed enter as they are: warm the nine before asof to 80 F (no HDD).
    so_far = WeatherIndex("HDD", date(2025, 1, 1), asof - timedelta(days=1)).value(rec)
    warm = rec.with_columns(pl.when(pl.col("date") < asof).then(80.0).otherwise(pl.col("tavg")).alias("tavg"))
    assert TRUTH.expected_index(jan, warm, asof) == pytest.approx(exact - so_far)
    # A season wholly ahead, CDD, and CAT by simulation and closed form.
    for index in (
        monthly("CDD", 2025, 7),
        WeatherIndex("CAT", date(2025, 3, 1), date(2025, 3, 31), unit="C"),
    ):
        e = TRUTH.expected_index(index, rec, asof)
        s = TRUTH.index_paths(index, rec, asof, n=20_000, seed=7)
        assert s.mean() == pytest.approx(e, abs=4 * s.std() / math.sqrt(s.size) + 1e-9)
    # Prices: the future is tick x expected index, discounted; a call on it is worth more than
    # the intrinsic value at the expected index.
    future = TRUTH.price(WeatherFuture(jan), rec, asof, rate=0.04)
    T = (jan.end - asof).days / 365
    assert future == pytest.approx(CME_US_TICK * exact * math.exp(-0.04 * T))
    call = TRUTH.price(WeatherOption(jan, round(exact)), rec, asof, n=40_000)
    assert call > CME_US_TICK * max(exact - round(exact), 0)
    with pytest.raises(ValueError, match="no temperature on asof"):
        TRUTH.expected_index(jan, rec.filter(pl.col("date") < asof), asof)
