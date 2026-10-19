"""PnL explain.

Goals:
- components add up to the actual PnL exactly, position by position;
- a futures book is all delta (no residual); only time passing is all theta; only rates moving
  is all rates; a small vol move is vega to first order;
- for options, gamma takes most of what delta misses on a big move, and the residual is small;
- curve moves are explained by bucket: a twist on a book fixing in two months is all delta
  (to second order);
- on two real consecutive days the residual of an option book is a small share of its PnL.
"""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_quick import offline  # noqa: F401  (autouse: recorded EIA and FRED data, no network)

import commoditiesq as cq
from commoditiesq.curves import DiscountCurve
from commoditiesq.pricing import AveragePriceOption, EuropeanOption, Future, Market
from commoditiesq.pricing.engines import Black76, TurnbullWakeman
from commoditiesq.risk import Position, explain_series, explain_summary, pnl_explain, twist

ASOF = date(2026, 1, 2)
B76 = Black76()


def _m(F: float = 70.0, vol: float = 0.35, rate: float = 0.04, asof: date = ASOF) -> Market:
    return Market(asof=asof, rate=rate, forwards={"CL": F}, vols={"CL": vol})


def _by(df: pl.DataFrame) -> dict[str, float]:
    return dict(zip(df["component"], df["pnl"], strict=True))


def test_components_add_up_and_futures_are_all_delta() -> None:
    book = [Position(Future("CL"), B76, 10.0)]
    out = _by(explain_summary(pnl_explain(book, _m(70.0), _m(72.5))))
    assert out["actual"] == pytest.approx(25.0)
    assert out["delta"] == pytest.approx(25.0, rel=1e-9)
    assert abs(out["unexplained"]) < 1e-6


def test_single_factor_moves() -> None:
    opt = EuropeanOption("CL", 72.0, ASOF + timedelta(days=90), "call")
    book = [Position(opt, B76, -100.0)]
    later = _m(asof=ASOF + timedelta(days=1))
    time_only = _by(explain_summary(pnl_explain(book, _m(), later)))
    assert time_only["theta"] == pytest.approx(time_only["actual"], rel=1e-12)
    assert time_only["theta"] > 0  # short the option: time decay earns
    rates_only = _by(explain_summary(pnl_explain(book, _m(), _m(rate=0.06))))
    assert rates_only["rates"] == pytest.approx(rates_only["actual"], rel=1e-12)
    vol_only = _by(explain_summary(pnl_explain(book, _m(), _m(vol=0.36))))
    assert vol_only["vega"] == pytest.approx(vol_only["actual"], rel=0.02)
    curve_only = _by(explain_summary(pnl_explain(
        book, _m(), replace(_m(), discount_curve=DiscountCurve.flat(ASOF, 0.05)))))  # fmt: skip
    assert curve_only["rates"] == pytest.approx(curve_only["actual"], rel=1e-12)


def test_gamma_takes_up_what_delta_misses() -> None:
    opt = EuropeanOption("CL", 70.0, ASOF + timedelta(days=60), "call")
    out = _by(explain_summary(pnl_explain([Position(opt, B76, 1.0)], _m(70.0), _m(76.0))))
    missed_by_delta = out["actual"] - out["delta"]
    assert out["gamma"] > 0
    assert abs(out["unexplained"]) < 0.25 * abs(missed_by_delta)
    for row in pnl_explain([Position(opt, B76, 1.0)], _m(70.0), _m(76.0)).partition_by("position"):
        parts = row.filter(pl.col("component") != "actual")["pnl"].sum()
        assert parts == pytest.approx(row.filter(pl.col("component") == "actual")["pnl"][0], abs=1e-12)


def test_curve_moves_are_explained_by_bucket() -> None:
    from test_tenor_risk import MARKET as CURVED
    from test_tenor_risk import MONTHS

    apo = AveragePriceOption("CL", 1.0, tuple(MONTHS[1] + timedelta(days=d) for d in range(0, 25, 3)))
    far = AveragePriceOption("CL", 1.0, tuple(MONTHS[9] + timedelta(days=d) for d in range(0, 25, 3)))
    book = [Position(apo, TurnbullWakeman(), 1.0), Position(far, TurnbullWakeman(), -1.0)]
    moved = twist("steepen", "CL", front=0.02, back=-0.01, years=1.0).apply(CURVED)
    out = _by(explain_summary(pnl_explain(book, CURVED, moved)))
    assert out["delta"] == pytest.approx(out["actual"], rel=0.01)
    assert abs(out["unexplained"]) < 0.01 * abs(out["actual"])


def test_real_day_over_day(tmp_path: Path) -> None:
    """CL options on 4 and 5 April 2024 (recorded EIA settlements, realised vols from each day)."""
    m0 = cq.market(["CL"], date(2024, 4, 4), rate=0.05, data_home=tmp_path)
    m1 = cq.market(["CL"], date(2024, 4, 5), rate=0.05, data_home=tmp_path)
    second = m0.curves["CL"].labels[1]
    F = m0.forward(second)
    expiry = date(2024, 5, 15)
    book = [
        Position(EuropeanOption(second, round(F), expiry, "call"), B76, -50.0),
        Position(EuropeanOption(second, round(F) - 5, expiry, "put"), B76, 30.0),
        Position(Future(second), B76, 20.0),
    ]
    out = _by(explain_summary(pnl_explain(book, m0, m1)))
    assert abs(out["actual"]) > 1.0
    assert abs(out["unexplained"]) < 0.05 * abs(out["actual"])


def test_errors() -> None:
    book = [Position(Future("CL"), B76, 1.0)]
    with pytest.raises(ValueError, match="before"):
        pnl_explain(book, _m(asof=ASOF + timedelta(days=1)), _m())
    with pytest.raises(KeyError, match="CL"):
        pnl_explain(book, _m(), Market(asof=ASOF, rate=0.04, forwards={"NG": 3.0}, vols={"NG": 0.5}))
    assert explain_series(book, [_m()]).is_empty()
    series = explain_series(
        book, [_m(70.0), _m(71.0, asof=ASOF + timedelta(days=1)), _m(70.5, asof=ASOF + timedelta(days=2))]
    )
    actual = series.filter(pl.col("component") == "actual")["pnl"].to_numpy()
    assert np.allclose(actual, [1.0, -0.5])
