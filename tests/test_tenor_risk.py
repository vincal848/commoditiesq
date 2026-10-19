"""Tenor-level risk and stress tests.

Goals:
- bucket deltas add up to the parallel delta, and land only in the periods a position fixes in
  (plus the flat-forward bucket for products without a delivery date);
- a curve twist hits a calendar spread by its tenor exposure, checked by hand;
- stress equals full revaluation, parallel scenarios equal scenario_pnl, results sort worst
  first; historical scenarios are the log move between two dates; vol shifts reach options.
"""

import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from commoditiesq.curves import ForwardCurve
from commoditiesq.pricing import AveragePriceOption, EuropeanOption, Future, Market, greeks
from commoditiesq.pricing.engines import Black76, TurnbullWakeman
from commoditiesq.risk import (
    Position,
    Scenario,
    bucket_deltas,
    from_history,
    parallel,
    portfolio_value,
    scenario_pnl,
    stress,
    twist,
)

ASOF = date(2026, 1, 2)
MONTHS = [date(2026 + (m > 12), (m - 1) % 12 + 1, 1) for m in range(2, 14)]


def _curve(prices: list[float]) -> ForwardCurve:
    starts = MONTHS
    ends = [(d.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1) for d in starts]
    return ForwardCurve(
        ASOF,
        tuple(f"CL{d:%b%y}" for d in starts),
        np.array(starts, dtype="datetime64[D]"),
        np.array(ends, dtype="datetime64[D]"),
        np.array(prices, dtype=np.float64),
        "USD/bbl",
    )


CURVE = _curve([72.0 - 0.5 * i for i in range(12)])  # backwardated
MARKET = Market(asof=ASOF, rate=0.04, forwards={"CL": 72.0}, curves={"CL": CURVE}, vols={"CL": 0.35})
TW, B76 = TurnbullWakeman(), Black76()


def _apo(month: date, strike: float = 70.0, kind: str = "call") -> AveragePriceOption:
    days = tuple(month + timedelta(days=d) for d in range(0, 25, 3))
    return AveragePriceOption("CL", strike, days, kind)  # type: ignore[arg-type]


def test_bucket_deltas_sum_to_the_parallel_delta() -> None:
    book = [Position(_apo(MONTHS[1]), TW, 10.0), Position(_apo(MONTHS[4], 68.0, "put"), TW, -5.0),
            Position(Future("CL"), B76, 3.0)]  # fmt: skip
    buckets = bucket_deltas(book, MARKET)
    parallel_delta = sum(q.quantity * greeks(q.engine, q.product, MARKET)["delta"] for q in book)
    assert buckets["delta"].sum() == pytest.approx(parallel_delta, rel=1e-6)
    by_label = dict(zip(buckets["label"], buckets["delta"], strict=True))
    assert by_label["forward"] == pytest.approx(3.0)  # the future reads the flat forward
    assert by_label[CURVE.labels[1]] > 0  # long call fixing in March
    assert by_label[CURVE.labels[4]] > 0  # short put fixing in June: positive delta
    others = [lbl for lbl in CURVE.labels if lbl not in (CURVE.labels[1], CURVE.labels[4])]
    assert all(by_label[lbl] == 0.0 for lbl in others)
    row = buckets.filter(pl.col("label") == CURVE.labels[1]).row(0, named=True)
    assert row["delivery_start"] == MONTHS[1]
    assert row["dollar_delta"] == pytest.approx(row["delta"] * CURVE.price[1])


def test_twist_hits_a_calendar_spread_by_tenor() -> None:
    """Long March, short December (deep in-the-money calls, about +-1 delta each). A twist
    of +10% at the front, 0 at one year: the March leg gains, December barely moves."""
    long_front, short_back = _apo(MONTHS[1], 1.0), _apo(MONTHS[10], 1.0)
    book = [Position(long_front, TW, 1.0), Position(short_back, TW, -1.0)]
    s = twist("steepen", "CL", front=0.10, back=0.0, years=1.0)
    pnl = stress(book, MARKET, [s])["pnl"][0]
    moved = s.apply(MARKET)
    by_hand = (TW.price(long_front, moved) - TW.price(long_front, MARKET)) - (
        TW.price(short_back, moved) - TW.price(short_back, MARKET)
    )
    assert pnl == pytest.approx(by_hand, rel=1e-12)
    front_t = (MONTHS[1] + timedelta(days=14) - ASOF).days / 365
    back_t = (MONTHS[10] + timedelta(days=15) - ASOF).days / 365
    assert moved.curves["CL"].price[1] / CURVE.price[1] == pytest.approx(
        math.exp(0.10 * (1 - front_t)), rel=1e-3
    )
    assert pnl > 0
    assert pnl == pytest.approx(
        math.exp(-0.04 * 0.2) * CURVE.price[1] * (math.exp(0.1 * (1 - front_t)) - 1)
        - math.exp(-0.04 * 0.9) * CURVE.price[10] * (math.exp(0.1 * (1 - back_t)) - 1),
        rel=0.05,
    )


def test_stress_is_full_revaluation_sorted_worst_first() -> None:
    book = [Position(Future("CL"), B76, 10.0), Position(_apo(MONTHS[2]), TW, -20.0)]
    scenarios = [parallel("down 30%", {"CL": math.log(0.7)}), parallel("up 20%", {"CL": math.log(1.2)})]
    out = stress(book, MARKET, scenarios)
    expected = scenario_pnl(book, MARKET, [s.shocks for s in scenarios])  # type: ignore[misc]
    assert dict(zip(out["scenario"], out["pnl"], strict=True)) == pytest.approx(
        {"down 30%": expected[0], "up 20%": expected[1]}
    )
    assert out["pnl"].is_sorted()


def test_vol_shifts_reach_options() -> None:
    opt = EuropeanOption("CL", 72.0, ASOF + timedelta(days=60), "call")
    book = [Position(opt, B76, -100.0)]
    pnl = stress(book, MARKET, [parallel("vol +10", {}, {"CL": 0.10})])["pnl"][0]
    up = Market(asof=ASOF, rate=0.04, forwards={"CL": 72.0}, vols={"CL": 0.45})
    assert pnl == pytest.approx(-100.0 * (B76.price(opt, up) - B76.price(opt, MARKET)), rel=1e-12)
    assert pnl < 0


def test_from_history_is_the_log_move_between_two_dates() -> None:
    levels = pl.DataFrame({"date": [date(2020, 3, 6), date(2020, 3, 9)], "CL": [41.28, 31.13]})
    s = from_history("9 Mar 2020", levels, date(2020, 3, 6), date(2020, 3, 9))
    assert s.shocks["CL"] == pytest.approx(math.log(31.13 / 41.28))
    with pytest.raises(ValueError, match="no row"):
        from_history("x", levels, date(2020, 3, 6), date(2020, 3, 10))
    negative = levels.with_columns(pl.Series("CL", [18.27, -37.63]))
    with pytest.raises(ValueError, match="positive"):
        from_history("x", negative, date(2020, 3, 6), date(2020, 3, 9))


def test_scenarios_must_name_market_underlyings() -> None:
    with pytest.raises(KeyError, match="HH"):
        Scenario("gas", {"HH": 0.5}).apply(MARKET)
    assert portfolio_value([Position(Future("CL"), B76)], parallel("none", {}).apply(MARKET)) == 72.0


def test_twist_holds_the_back_move_beyond_its_tenor() -> None:
    moved = twist("front up", "CL", front=0.2, back=-0.05, years=0.5).apply(MARKET)
    ratio = moved.curves["CL"].price / CURVE.price
    assert ratio[0] > ratio[3] > ratio[6]  # falling through the first half year
    assert np.allclose(ratio[6:], math.exp(-0.05), rtol=0, atol=1e-15)  # beyond 0.5 years: the back move
    with pytest.raises(ValueError, match="years"):
        twist("x", "CL", 0.1, 0.0, years=0.0)


def test_root_shocks_move_contracts_priced_by_code() -> None:
    """cq.market keys every contract by code ("CLMar26") as well as the root; a scenario on the
    root must move those too, at their own period of the curve, unless it names them."""
    by_code = {label: float(p) for label, p in zip(CURVE.labels, CURVE.price, strict=True)}
    m = replace(MARKET, forwards={**MARKET.forwards, **by_code}, vols={**MARKET.vols, CURVE.labels[2]: 0.3})
    book = [Position(Future(CURVE.labels[2]), B76, 1.0)]
    s = twist("front up", "CL", front=0.10, back=0.0, years=1.0)
    moved = s.apply(m)
    assert moved.forward(CURVE.labels[2]) == pytest.approx(moved.curves["CL"].price[2], rel=1e-12)
    assert stress(book, m, [s])["pnl"][0] > 0
    explicit = Scenario("own move", {"CL": 0.10, CURVE.labels[2]: -0.05}).apply(m)
    assert explicit.forward(CURVE.labels[2]) == pytest.approx(CURVE.price[2] * math.exp(-0.05))
    assert parallel("vol", {}, {"CL": 0.05}).apply(m).vol(CURVE.labels[2]) == pytest.approx(0.35)
    # VaR on root returns covers the contract position (it used to say "no risk factor").
    from commoditiesq.risk import historical_var

    returns = pl.DataFrame({"CL": [0.01, -0.02, 0.015, -0.01]})
    res = historical_var(book, m, returns, alpha=0.75)
    assert res.pnl.tolist() == pytest.approx([float(CURVE.price[2]) * math.expm1(r) for r in returns["CL"]])
