"""Desk operations: blotter and MTM, limits, the historical scenario library, SPAN margin.

Goals:
- MTM: unrealized is value minus cost (q (F - traded) for a future), day PnL telescopes (the
  sum of day PnLs is the change in unrealized), new trades count in full, currencies convert;
- limits measure what they say on books with known answers (a future's dollar delta is q F,
  its vega 0; a calendar spread nets in delta and not in gross), scope by root takes the root's
  contracts and nothing else, and the status thresholds are right;
- every library window builds from a price history, snapping to the last trading day;
- SPAN: the 16 scenarios are the methodology's grid; a long future's scan risk is q F x the
  scan range (the full down move, which beats 33% of three times it); a calendar spread nets in
  the scan and pays the spread charge; the short option minimum binds when larger.
"""

import math
from dataclasses import replace
from datetime import date, timedelta
from itertools import pairwise

import numpy as np
import polars as pl
import pytest

from commoditiesq.curves import ForwardCurve
from commoditiesq.desk import (
    HISTORICAL,
    Blotter,
    Limit,
    Trade,
    book_summary,
    contracts,
    historical_scenarios,
    limit_report,
    measure,
    mtm_report,
    root_of,
    scan_range_from_history,
    span_margin,
    span_scenarios,
)
from commoditiesq.pricing import AveragePriceOption, EuropeanOption, Future, Market, SpreadOption
from commoditiesq.pricing.engines import Black76, Kirk, TurnbullWakeman
from commoditiesq.risk.var import Position

D0, D1 = date(2024, 4, 4), date(2024, 4, 5)
B76 = Black76()


def _market(asof: date, cl: float, ng: float = 1.8, gbp: float = 1.26) -> Market:
    curve = ForwardCurve(
        asof, ("CLM24", "CLN24"),
        np.array(["2024-06-01", "2024-07-01"], dtype="datetime64[D]"),
        np.array(["2024-06-30", "2024-07-31"], dtype="datetime64[D]"),
        np.array([cl, cl - 0.5]), "USD/bbl",
    )  # fmt: skip
    forwards = {"CL": cl, "CLM24": cl, "CLN24": cl - 0.5, "NG": ng, "NBP": 0.75}
    vols = {"CL": 0.3, "CLM24": 0.3, "CLN24": 0.29, "NG": 0.6, "NBP": 0.5}
    corr = {("CLM24", "CLN24"): 0.98}
    return Market(asof=asof, rate=0.05, forwards=forwards, vols=vols, correlations=corr,
                  curves={"CL": curve}, fx={"GBP": gbp})  # fmt: skip


def _blotter() -> Blotter:
    return Blotter([
        Trade("t1", D0, Future("CLM24"), contracts("CL", 2), 85.0, book="crude"),
        Trade("t2", D1, Future("CLN24"), -contracts("CL", 1), 85.0, book="crude"),
        Trade("t3", D0, Future("NBP"), 1000.0, 0.70, currency="GBP", book="gas"),
        Trade("t4", D0, EuropeanOption("CLM24", 90.0, date(2024, 5, 16)), 1000.0, 1.5, book="crude"),
    ])  # fmt: skip


def test_contracts_use_the_point_value() -> None:
    assert contracts("CL", 3) == 3000
    assert contracts("ZC", 2) == 100  # 5,000 bu quoted in cents: $50 a cent
    with pytest.raises(ValueError, match="duplicate"):
        Blotter([Trade("x", D0, Future("CL"), 1, 1), Trade("x", D0, Future("CL"), 1, 1)])


def test_mtm_unrealized_day_pnl_and_currency() -> None:
    b = _blotter()
    m0, m1 = _market(D0, 86.0, gbp=1.25), _market(D1, 87.0, gbp=1.26)
    r = mtm_report(b, m1, m0)
    row = {t: r.filter(pl.col("trade_id") == t).row(0, named=True) for t in r["trade_id"]}
    assert row["t1"]["unrealized"] == pytest.approx(2000 * (87.0 - 85.0))
    assert row["t1"]["day_pnl"] == pytest.approx(2000 * 1.0)
    assert row["t2"]["day_pnl"] == pytest.approx(row["t2"]["unrealized"])  # new today
    assert row["t2"]["unrealized"] == pytest.approx(-1000 * (86.5 - 85.0))
    assert row["t3"]["unrealized"] == pytest.approx(1000 * (0.75 - 0.70) * 1.26)
    assert row["t3"]["day_pnl"] == pytest.approx(1000 * 0.05 * (1.26 - 1.25))  # fx only
    # The day before, t2 did not exist.
    assert "t2" not in mtm_report(b, m0)["trade_id"].to_list()
    assert mtm_report(b, m0)["day_pnl"].null_count() == 3
    total = book_summary(r).filter(pl.col("book") == "TOTAL").row(0, named=True)
    assert total["unrealized"] == pytest.approx(r["unrealized"].sum())
    assert total["trades"] == 4
    with pytest.raises(ValueError, match="after this one"):
        mtm_report(b, m0, m1)


def test_day_pnl_telescopes() -> None:
    b = _blotter()
    days = [D1 + timedelta(days=k) for k in range(4)]
    markets = [_market(d, 87.0 + k * 0.7 - (k % 2) * 1.3, gbp=1.26 + 0.01 * k) for k, d in enumerate(days)]
    first = float(mtm_report(b, markets[0])["unrealized"].sum())
    last = float(mtm_report(b, markets[-1])["unrealized"].sum())
    summed = sum(float(mtm_report(b, m1, m0)["day_pnl"].sum()) for m0, m1 in pairwise(markets))
    assert summed == pytest.approx(last - first)


def test_limit_measures_and_status() -> None:
    m = _market(D1, 87.0)
    fut = [Position(Future("CLM24"), B76, 1000.0)]
    assert measure(fut, m, "delta") == pytest.approx(1000 * 87.0, rel=1e-6)
    assert measure(fut, m, "vega") == pytest.approx(0.0, abs=1e-9)
    assert measure(fut, m, "notional") == pytest.approx(87_000.0)
    spread = [Position(Future("CLM24"), B76, 1000.0), Position(Future("CLN24"), B76, -1000.0)]
    assert measure(spread, m, "delta") == pytest.approx(1000 * 0.5, rel=1e-4)
    assert measure(spread, m, "gross") == pytest.approx(1000 * (87.0 + 86.5), rel=1e-6)
    opt = [Position(EuropeanOption("CLM24", 90.0, date(2024, 5, 16)), B76, 1000.0)]
    vega = B76.greeks(opt[0].product, m)["vega"] * 1000 * 0.01
    assert measure(opt, m, "vega") == pytest.approx(vega, rel=1e-3)
    # Scope: CL takes CLM24/CLN24, not NG.
    assert root_of("CLN24", m) == "CL"
    assert root_of("NG", m) == "NG"
    book = [*fut, Position(Future("NG"), B76, 10_000.0)]
    assert measure(book, m, "delta", root="CL") == pytest.approx(87_000.0, rel=1e-6)
    limits = [
        Limit("cl delta", "delta", 100_000.0, root="CL"),  # 2,000 x 87 = 174,000 + option delta
        Limit("gas book", "delta", 10_000.0, book="gas"),  # 1,000 x 0.75 x 1.26 = 945
        Limit("crude gross", "gross", 500_000.0, book="crude", warn_at=0.5),
    ]
    rep = limit_report(_blotter(), m, limits)
    status = dict(zip(rep["name"], rep["status"], strict=True))
    assert status == {"cl delta": "breach", "gas book": "ok", "crude gross": "warn"}
    assert rep.filter(pl.col("name") == "gas book")["usage"][0] == pytest.approx(945.0, rel=1e-6)
    with pytest.raises(ValueError, match="needs returns"):
        limit_report(_blotter(), m, [Limit("v", "var", 1.0)])


def test_library_windows_build_from_history() -> None:
    days = [date(2008, 1, 1) + timedelta(days=k) for k in range(15 * 366)]
    days = [d for d in days if d.weekday() < 5]
    t = np.arange(len(days))
    levels = pl.DataFrame({"date": days, "CL": 60 + 10 * np.sin(t / 200), "NG": 4 + np.cos(t / 90)})
    built = historical_scenarios(levels)
    assert [s.name for s in built] == list(HISTORICAL)
    assert all(w.start < w.end for w in HISTORICAL.values())
    # 2008-07-03 is a Thursday; 2021-02-08 a Monday; a Saturday end snaps to Friday.
    uri = historical_scenarios(levels, ["2021 Winter Storm Uri"])[0]
    lv = dict(zip(levels["date"], levels["NG"], strict=True))
    assert uri.shocks["NG"] == pytest.approx(math.log(lv[date(2021, 2, 17)] / lv[date(2021, 2, 8)]))
    weekend = levels.filter(pl.col("date") != date(2022, 8, 26))
    peak = historical_scenarios(weekend, ["2022 European gas peak"])[0]
    assert peak.shocks["NG"] == pytest.approx(math.log(lv[date(2022, 8, 25)] / lv[date(2022, 7, 1)]))
    with pytest.raises(KeyError, match="no historical window"):
        historical_scenarios(levels, ["1929"])


def _scaled(m: Market, k: float) -> Market:
    c = m.curves["CL"]
    return replace(
        m, curves={"CL": replace(c, price=c.price * k)}, forwards={n: f * k for n, f in m.forwards.items()}
    )


def test_span_grid_and_scan_risk() -> None:
    grid = span_scenarios()
    assert len(grid) == 16
    assert [g[1] for g in grid[-2:]] == [3.0, -3.0]
    assert {g[3] for g in grid[:14]} == {1.0}
    assert {g[3] for g in grid[-2:]} == {0.33}
    m = _market(D1, 87.0)
    long = [Position(Future("CLM24"), B76, 1000.0)]
    est = span_margin(long, m, {"CL": 0.10})
    assert est.total == pytest.approx(1000 * 87.0 * 0.10)
    assert est.by_root["worst_scenario"][0].startswith("down 3/3")
    assert est.arrays.height == 16
    # A product fixing on the curve (a deep in-the-money June APO) moves with the curve.
    apo = AveragePriceOption("CL", 1.0, tuple(date(2024, 6, d) for d in range(3, 29)))
    value = TurnbullWakeman().price(apo, m)
    est = span_margin([Position(apo, TurnbullWakeman(), 1000.0)], m, {"CL": 0.10})
    assert est.total == pytest.approx(
        1000 * (value - TurnbullWakeman().price(apo, _scaled(m, 0.9))), rel=1e-6
    )
    # A calendar spread: the scan nets the legs; the spread charge puts the basis risk back.
    spread = [Position(Future("CLM24"), B76, 1000.0), Position(Future("CLN24"), B76, -1000.0)]
    est = span_margin(spread, m, {"CL": 0.10}, spread_charge={"CL": 0.4})
    row = est.by_root.row(0, named=True)
    assert row["scan_risk"] == pytest.approx(1000 * 0.5 * 0.10)
    assert row["spread_charge"] == pytest.approx(1000 * 0.4)
    assert est.total == pytest.approx(50.0 + 400.0)
    # A deep out-of-the-money short call scans to little; the short option minimum binds.
    short = [Position(EuropeanOption("CLM24", 200.0, date(2024, 5, 16)), B76, -1000.0)]
    est = span_margin(short, m, {"CL": 0.05}, {"CL": 0.05}, short_option_minimum={"CL": 0.25})
    assert est.total == pytest.approx(250.0)
    with pytest.raises(KeyError, match="no price scan range"):
        span_margin([Position(Future("NG"), B76, 1.0)], m, {"CL": 0.1})
    with pytest.raises(ValueError, match="cross-commodity"):
        span_margin([Position(SpreadOption("CL", "NG", 10.0, 0.0, date(2024, 5, 1)), Kirk(), 1.0)], m,
                    {"CL": 0.1, "NG": 0.1})  # fmt: skip


def test_scan_range_from_history() -> None:
    r = pl.DataFrame({"CL": [0.01, -0.01] * 50 + [0.01, 0.01]})
    # Two-day log moves are 0 except the last pair, 0.02: the 99% quantile of |e^x - 1|.
    expected = float(np.quantile(np.abs(np.expm1(np.convolve(r["CL"].to_numpy(), [1, 1], "valid"))), 0.99))
    assert scan_range_from_history(r)["CL"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="too few"):
        scan_range_from_history(pl.DataFrame({"CL": [0.01] * 5}))
