"""Point-in-time backtesting.

Goals:
- a strategy only ever sees rows whose available_utc is at or before the decision
  time, and sees all of them;
- trades execute at the first price published strictly after the decision and
  formed at or after it, never at one already known or set before the decision
  but published late; positions are marked to market; costs are per unit traded;
- metrics (total PnL, max drawdown, Sharpe, turnover) match hand computations;
- real event study: trade NG contract 1 from Wednesday's settle to Thursday's
  around the EIA storage report, using the weather model's estimate vs the
  5-year average (both public before Wednesday). Orders go in at 14:00 ET,
  before the 14:30 ET settlement they fill at. The harness's PnL equals an
  independent hand computation.
"""

import gzip
import math
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from commoditiesq.backtest import PointInTime, max_drawdown, run
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES, weekly_release_utc
from commoditiesq.instruments import NG

FIXTURES = Path(__file__).parent / "fixtures"
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _h(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def _prices(values: list[float], asset: str = "X", lag: float = 0.0) -> pl.DataFrame:
    """Hourly prices, each published `lag` hours after it formed."""
    utc = pl.Datetime("us", "UTC")
    return pl.DataFrame(
        {
            "observed_utc": [_h(i + 1) for i in range(len(values))],
            "available_utc": [_h(i + 1 + lag) for i in range(len(values))],
            "asset": asset,
            "price": values,
        },
        schema={"observed_utc": utc, "available_utc": utc, "asset": pl.String, "price": pl.Float64},
    )


# --- point in time -------------------------------------------------------------------------------


def test_view_holds_exactly_what_was_public() -> None:
    rng = np.random.default_rng(0)
    stamps = sorted(_h(float(x)) for x in rng.uniform(0, 100, 200))
    frame = pl.DataFrame(
        {"available_utc": stamps, "v": range(200)},
        schema={"available_utc": pl.Datetime("us", "UTC"), "v": pl.Int64},
    )
    pit = PointInTime({"a": frame, "b": frame.head(50)})
    for t in (_h(0.0), _h(17.3), _h(50.0), _h(200.0)):
        view = pit.view(t)
        for name, full in (("a", frame), ("b", frame.head(50))):
            assert (view[name]["available_utc"] <= t).all()
            assert view[name].height == full.filter(pl.col("available_utc") <= t).height
    # Published at exactly the decision time counts as known.
    assert pit.view(stamps[10])["a"].height == 11


def test_point_in_time_requires_available_utc() -> None:
    with pytest.raises(ValueError, match="available_utc"):
        PointInTime({"a": pl.DataFrame({"v": [1]})})


# --- execution and accounting --------------------------------------------------------------------


def test_buy_and_hold() -> None:
    res = run(lambda t, view: {"X": 1.0}, PointInTime({}), _prices([100, 101, 103, 102]), [_h(0.5)])
    assert res.trades["price"].to_list() == [100.0]
    assert res.equity["equity"].to_list() == [0.0, 1.0, 3.0, 2.0]
    assert res.total_pnl == pytest.approx(2.0)


def test_never_trades_at_an_already_known_price() -> None:
    # Decision at exactly the moment the first price is published: it fills at the next one.
    res = run(lambda t, view: {"X": 1.0}, PointInTime({}), _prices([100, 101, 103, 102]), [_h(1.0)])
    assert res.trades["price"].to_list() == [101.0]
    assert res.total_pnl == pytest.approx(1.0)


def test_never_fills_at_a_price_formed_before_the_decision() -> None:
    """Prices published 3 hours after they form: a decision at hour 2.5 must not fill at
    the hour-1 or hour-2 price (both still unpublished, both already set)."""
    res = run(lambda t, view: {"X": 1.0}, PointInTime({}), _prices([100, 101, 103, 102], lag=3), [_h(2.5)])
    assert res.trades["price"].to_list() == [103.0]
    assert res.trades["exec_utc"].to_list() == [_h(6)]


def test_prices_need_their_formation_time() -> None:
    bare = _prices([100, 101]).drop("observed_utc")
    with pytest.raises(ValueError, match="observed_utc"):
        run(lambda t, view: {"X": 1.0}, PointInTime({}), bare, [_h(0.5)])
    res = run(lambda t, view: {"X": 1.0}, PointInTime({}), bare, [_h(0.5)], observed=None)
    assert res.trades["price"].to_list() == [100.0]


def test_costs_per_unit_traded() -> None:
    targets = iter([{"X": 2.0}, {"X": 0.0}])
    res = run(
        lambda t, view: next(targets),
        PointInTime({}),
        _prices([100, 101, 103, 102]),
        [_h(0.5), _h(2.5)],
        cost_per_unit=0.25,
    )
    # Buy 2 at 100, sell 2 at 103: 6 of profit, 4 units traded at 0.25.
    assert res.total_pnl == pytest.approx(6.0 - 4 * 0.25)
    assert res.turnover == pytest.approx(4.0)


def test_strategy_sees_only_published_data() -> None:
    settle = pl.DataFrame(
        {"available_utc": [_h(10), _h(20)], "settle": [50.0, 60.0]},
        schema={"available_utc": pl.Datetime("us", "UTC"), "settle": pl.Float64},
    )
    seen: list[float | None] = []

    def strategy(t: datetime, view: dict[str, pl.DataFrame]) -> dict[str, float]:
        latest = view["settle"]
        seen.append(latest["settle"][-1] if latest.height else None)
        return {}

    run(strategy, PointInTime({"settle": settle}), _prices([1.0] * 30), [_h(5), _h(15), _h(25)])
    assert seen == [None, 50.0, 60.0]


def test_unfillable_orders_are_reported_not_silently_dropped() -> None:
    targets = iter([{"X": 1.0}, {"X": 0.0}])
    res = run(lambda t, view: next(targets), PointInTime({}), _prices([100, 101]), [_h(0.5), _h(5.0)])
    assert res.trades["qty"].to_list() == [1.0]  # nothing to sell into after the last price
    assert res.unfilled.select("asset", "qty").rows() == [("X", -1.0)]


def test_max_drawdown() -> None:
    assert max_drawdown(np.array([0.0, 5.0, 2.0, 7.0, 1.0, 3.0])) == pytest.approx(6.0)
    assert max_drawdown(np.array([0.0, 1.0, 2.0])) == 0.0


def test_sharpe_from_daily_equity_changes() -> None:
    """Sharpe uses one equity change per day, whatever the number of marks."""
    days = [T0 + timedelta(days=d) for d in range(5)]
    stamps = [d + timedelta(hours=h) for d in days for h in (15, 20)]  # two prices a day
    values = [100, 100.5, 101, 101.2, 103, 102.7, 102, 102.1, 104, 104.0]
    utc = pl.Datetime("us", "UTC")
    prices = pl.DataFrame(
        {"observed_utc": stamps, "available_utc": stamps, "asset": "X", "price": values},
        schema={"observed_utc": utc, "available_utc": utc, "asset": pl.String, "price": pl.Float64},
    )
    res = run(lambda t, view: {"X": 1.0}, PointInTime({}), prices, [T0])
    close = np.array(values[1::2]) - 100.0  # equity at each day's last mark
    changes = np.diff(close)
    expected = changes.mean() / changes.std(ddof=1) * math.sqrt(252)
    assert res.sharpe(periods_per_year=252) == pytest.approx(expected)


def test_simultaneous_prices_mark_together() -> None:
    """Two assets priced at the same instant: one mark with both new prices, and a
    position is never valued at zero for want of a price seen first."""
    stamps = [_h(1), _h(1), _h(2), _h(2)]
    utc = pl.Datetime("us", "UTC")
    prices = pl.DataFrame(
        {"observed_utc": stamps, "available_utc": stamps, "asset": ["A", "B", "A", "B"],
         "price": [10.0, 50.0, 11.0, 48.0]},
        schema={"observed_utc": utc, "available_utc": utc, "asset": pl.String, "price": pl.Float64},
    )  # fmt: skip
    res = run(lambda t, view: {"A": 1.0, "B": 1.0}, PointInTime({}), prices, [_h(0.5)])
    assert res.equity["equity"].to_list() == [0.0, pytest.approx(-1.0)]


# --- real event study: NG around the EIA storage report ------------------------------------------

ET = ZoneInfo("America/New_York")


def test_storage_report_event_study_accounting() -> None:
    import test_storage_model as storage_tests

    from commoditiesq.fundamentals import walk_forward

    weeks = storage_tests._real_weeks()
    est = walk_forward(weeks, first_year=2016).join(weeks.select("period_end", "hdd_known"), on="period_end")
    estimates = est.select(
        pl.col("hdd_known").alias("available_utc"), "period_end", "predicted", "benchmark"
    ).sort("available_utc")

    raw = {"NG1": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES['NG'][0]}.xls.gz").read_bytes())}
    fut = fetcher("futures_settlements", "eia").transform(
        raw, FuturesQuery(date(2016, 1, 1), date(2024, 4, 5), ("NG",), 1)
    )
    settled = pl.col("trade_date").dt.combine(pl.time(14, 30)).dt.replace_time_zone(str(ET))
    prices = fut.select(
        settled.dt.convert_time_zone("UTC").alias("observed_utc"),
        "available_utc",
        pl.col("contract").alias("asset"),
        pl.col("settle").alias("price"),
    )

    # Wednesday 14:00 ET: enter contract 1 against the expected surprise; Thursday 14:00 ET: flat.
    # Only normal weeks (report Thursday 10:30 ET), so the window spans the release.
    report_weeks = est.filter(pl.col("period_end") < date(2024, 3, 22))["period_end"].to_list()
    decisions, plan = [], {}
    for friday in report_weeks:
        release = weekly_release_utc(friday, "gas").astimezone(ET)
        if (release.date(), release.time()) != (friday + timedelta(days=6), time(10, 30)):
            continue
        wed = datetime.combine(friday + timedelta(days=5), time(14), ET).astimezone(UTC)
        thu = datetime.combine(friday + timedelta(days=6), time(14), ET).astimezone(UTC)
        decisions += [wed, thu]
        plan[wed] = friday

    held: dict[str, str] = {}

    def strategy(t: datetime, view: dict[str, pl.DataFrame]) -> dict[str, float]:
        if t not in plan:  # Thursday: close whatever Wednesday opened
            return {held.pop("contract"): 0.0} if "contract" in held else {}
        row = view["estimates"].filter(pl.col("period_end") == plan[t])
        live = view["settles"].filter(pl.col("trade_date") == view["settles"]["trade_date"].max())
        if row.is_empty() or live.is_empty():
            return {}
        contract = live["contract"][0]
        start = live["delivery_start"][0]
        if NG.contract(start.year, start.month).expiry <= plan[t] + timedelta(days=6):
            return {}  # contract 1 expires before Thursday: nothing to exit into
        held["contract"] = contract
        surprise = row["predicted"][0] - row["benchmark"][0]  # bigger injection than usual: bearish
        return {contract: -float(np.sign(surprise))}

    res = run(strategy, PointInTime({"estimates": estimates, "settles": fut}), prices, decisions)

    # Independent check: position x (first settle formed after the exit decision - the same
    # for the entry). That is Thursday's and Wednesday's settle unless a day is missing.
    by_asset = {a: g.sort("available_utc") for (a,), g in prices.group_by("asset")}

    def fill(asset: str, t: datetime) -> float:
        later = by_asset[asset].filter((pl.col("observed_utc") >= t) & (pl.col("available_utc") > t))
        return float(later.sort("observed_utc")["price"][0])

    trades = res.trades
    opens = trades.filter(pl.col("qty") != 0).sort("decision_utc")
    manual = 0.0
    for i in range(0, opens.height, 2):
        entry, exit_ = opens.row(i, named=True), opens.row(i + 1, named=True)
        assert entry["asset"] == exit_["asset"]
        assert entry["price"] == fill(entry["asset"], entry["decision_utc"])
        manual += entry["qty"] * (fill(exit_["asset"], exit_["decision_utc"]) - entry["price"])
    assert opens.height > 300
    same_day = trades.filter(
        pl.col("exec_utc").dt.convert_time_zone(str(ET)).dt.date()
        == pl.col("decision_utc").dt.convert_time_zone(str(ET)).dt.date()
    )
    assert same_day.height / trades.height > 0.98  # nearly every order fills at that day's settle
    assert res.unfilled.is_empty()
    assert res.total_pnl == pytest.approx(manual, abs=1e-9)
