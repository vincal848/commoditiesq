"""Futures backtest with contract mechanics.

Goals:
- rolls happen on the roll day, both legs at that day's settles, and a held position's PnL is
  contract size x the same-contract settle changes (checked by hand on synthetic settles and
  against the difference-adjusted continuous series on real CL settles);
- costs are commission plus slippage ticks per contract per side, rolls included;
- targets are whole contracts; fills respect the point-in-time rule (formed at or after the
  decision); interest accrues on equity; margin breaches are reported.
"""

import gzip
from datetime import UTC, date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from commoditiesq.backtest import FuturesCosts, PointInTime, contracts_for, run_futures
from commoditiesq.backtest.engine import Strategy
from commoditiesq.curves import continuous_series
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.instruments import CL

ET = ZoneInfo("America/New_York")
FIXTURES = Path(__file__).parent / "fixtures"


def _stamp(d: date, hh: int, mm: int = 0) -> datetime:
    return datetime.combine(d, time(hh, mm), ET).astimezone(UTC)


def _settles(days: list[date], prices: dict[str, list[float]]) -> pl.DataFrame:
    """Synthetic CL settles: one price list per contract code (CLG26 = Feb 2026, ...)."""
    month = {"F": 1, "G": 2, "H": 3, "J": 4, "K": 5}
    rows = []
    for code, series in prices.items():
        start = date(2000 + int(code[-2:]), month[code[2]], 1)
        for d, p in zip(days, series, strict=True):
            rows.append(
                {"trade_date": d, "root": "CL", "contract": code, "delivery_start": start, "settle": p,
                 "observed_utc": _stamp(d, 14, 30), "available_utc": _stamp(d, 17)}
            )  # fmt: skip
    utc = pl.Datetime("us", "UTC")
    return pl.DataFrame(rows, schema={"trade_date": pl.Date, "root": pl.String, "contract": pl.String,
                                      "delivery_start": pl.Date, "settle": pl.Float64,
                                      "observed_utc": utc, "available_utc": utc})  # fmt: skip


# CLG26 (Feb 2026) expires 2026-01-20; with roll_offset=2 its last day held is 2026-01-15.
DAYS = [date(2026, 1, d) for d in (12, 13, 14, 15, 16, 20)]
FRONT = [60.0, 61.0, 60.5, 62.0, 63.0, 64.0]
NEXT = [60.5, 61.2, 61.0, 62.3, 63.5, 64.2]
SETTLES = _settles(DAYS, {"CLG26": FRONT, "CLH26": NEXT})


def _hold(qty: float) -> Strategy:
    return lambda t, view: {"CL": qty}


def test_roll_day_and_pnl_by_hand() -> None:
    assert CL.contract(2026, 2).expiry == date(2026, 1, 20)
    res = run_futures(
        _hold(2), PointInTime({}), SETTLES, [_stamp(DAYS[0], 9)], capital=100_000, roll_offset=2
    )
    t = res.trades
    assert t.select("trade_date", "contract", "qty", "reason").rows() == [
        (date(2026, 1, 12), "CLG26", 2, "signal"),
        (date(2026, 1, 15), "CLG26", -2, "roll"),
        (date(2026, 1, 15), "CLH26", 2, "roll"),
    ]
    # 2 x 1000 x (Feb 60 -> 62 on the roll day, then Mar 62.3 -> 64.2)
    assert res.total_pnl == pytest.approx(2 * 1000 * ((62.0 - 60.0) + (64.2 - 62.3)))
    assert res.equity["trade_date"].to_list() == DAYS


def test_costs_per_contract_per_side_including_rolls() -> None:
    costs = FuturesCosts(commission=2.5, slippage_ticks=1.0)  # 1 tick of CL = $10 a contract
    res = run_futures(_hold(2), PointInTime({}), SETTLES, [_stamp(DAYS[0], 9)], 100_000, 2, costs)
    assert res.costs == pytest.approx(3 * 2 * (2.5 + 10.0))  # entry + two roll legs, 2 contracts each
    free = run_futures(_hold(2), PointInTime({}), SETTLES, [_stamp(DAYS[0], 9)], 100_000, 2)
    assert res.total_pnl == pytest.approx(free.total_pnl - res.costs)
    assert res.contracts_traded == 6


def test_whole_contracts_and_notional_sizing() -> None:
    res = run_futures(_hold(1.6), PointInTime({}), SETTLES, [_stamp(DAYS[0], 9)], 100_000, 2)
    assert res.trades["qty"][0] == 2
    assert contracts_for({"CL": 250_000.0}, {"CL": 62.0}) == {"CL": 4}  # 250k / 62k a contract


def test_fills_only_at_settles_formed_after_the_decision() -> None:
    # Decided at 15:00 ET on the 13th, after that day's 14:30 settle: fills on the 14th.
    res = run_futures(_hold(1), PointInTime({}), SETTLES, [_stamp(DAYS[1], 15)], 100_000, 2)
    first = res.trades.row(0, named=True)
    assert (first["trade_date"], first["price"]) == (date(2026, 1, 14), 60.5)


def test_entering_on_the_roll_day_goes_straight_to_the_next_contract() -> None:
    res = run_futures(_hold(1), PointInTime({}), SETTLES, [_stamp(DAYS[3], 9)], 100_000, 2)
    assert res.trades.select("contract", "reason").rows() == [("CLH26", "signal")]


def test_interest_and_margin() -> None:
    flat = run_futures(lambda t, v: {}, PointInTime({}), SETTLES, [], capital=1_000_000, cash_rate=0.05)
    days = (DAYS[-1] - DAYS[0]).days
    assert flat.total_pnl == pytest.approx(1_000_000 * 0.05 * days / 365, rel=1e-3)  # compounding is tiny
    levered = run_futures(_hold(20), PointInTime({}), SETTLES, [_stamp(DAYS[0], 9)], capital=50_000,
                          roll_offset=2, margin_rate=0.1)  # fmt: skip
    # 20 contracts x 60,000 x 10% = 120,000 of margin against 50,000 of equity.
    assert levered.margin_breaches.height == len(DAYS)
    assert levered.equity["margin"][0] == pytest.approx(20 * 1000 * 60.0 * 0.1)


def test_strategy_sees_only_published_settles() -> None:
    seen: list[date | None] = []

    def strategy(t: datetime, view: dict[str, pl.DataFrame]) -> dict[str, float]:
        s = view["settles"]
        seen.append(s["trade_date"].to_list()[-1] if s.height else None)
        return {}

    run_futures(strategy, PointInTime({}), SETTLES, [_stamp(DAYS[0], 16), _stamp(DAYS[0], 18)], 100_000)
    assert seen == [None, DAYS[0]]  # the 12th's settle is public at 17:00 ET


def test_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="observed_utc"):
        run_futures(_hold(1), PointInTime({}), SETTLES.drop("observed_utc"), [], 100_000)
    with pytest.raises(ValueError, match="NG"):
        run_futures(lambda t, v: {"NG": 1}, PointInTime({}), SETTLES, [_stamp(DAYS[0], 9)], 100_000)


def test_long_cl_equals_the_difference_adjusted_continuous_series() -> None:
    """Real CL settles 2021-2023, one contract held throughout and rolled 5 business days
    before expiry: PnL is 1000 x the change of the difference-adjusted continuous series
    rolled the same way (an independent implementation of the same roll)."""
    raw = {
        f"CL{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES['CL'][n - 1]}.xls.gz").read_bytes())
        for n in (1, 2)
    }
    query = FuturesQuery(date(2021, 1, 1), date(2023, 12, 31), ("CL",), 2)
    fut = fetcher("futures_settlements", "eia").transform(raw, query)
    cont = continuous_series(fut, "CL", adjust="difference", roll_offset=5)
    settled = pl.col("trade_date").dt.combine(pl.time(14, 30)).dt.replace_time_zone(str(ET))
    fut = fut.with_columns(settled.dt.convert_time_zone("UTC").alias("observed_utc"))
    first: date = fut["trade_date"].to_list()[0]
    res = run_futures(_hold(1), PointInTime({}), fut, [_stamp(first, 9)], 1_000_000, roll_offset=5)
    expected = 1000 * (cont["adjusted"][-1] - cont["adjusted"][0])
    assert res.total_pnl == pytest.approx(expected, abs=1e-6)
    rolls = int((cont["contract"] != cont["contract"].shift(1)).sum())  # contract changes (first row null)
    assert rolls == 36
    assert (res.trades["reason"] == "roll").sum() == 2 * rolls  # two legs per roll
    assert np.isfinite(res.sharpe())


def test_contracts_quoted_in_cents_are_valued_in_dollars() -> None:
    """Corn is quoted in cents per bushel: one contract (5,000 bu) gains $50 per cent. Valuing
    it by size alone overstated PnL a hundredfold (NBP in pence had the same bug)."""
    days = [date(2026, 1, d) for d in (5, 6, 7)]
    utc = pl.Datetime("us", "UTC")
    corn = pl.DataFrame(
        {"trade_date": days, "root": "ZC", "contract": "ZCH26", "delivery_start": date(2026, 3, 1),
         "settle": [440.0, 445.5, 443.25], "observed_utc": [_stamp(d, 14, 15) for d in days],
         "available_utc": [_stamp(d, 17) for d in days]},
        schema={"trade_date": pl.Date, "root": pl.String, "contract": pl.String, "delivery_start": pl.Date,
                "settle": pl.Float64, "observed_utc": utc, "available_utc": utc},
    )  # fmt: skip
    res = run_futures(lambda t, v: {"ZC": 2}, PointInTime({}), corn, [_stamp(days[0], 9)], 100_000,
                      costs=FuturesCosts(slippage_ticks=1))  # fmt: skip
    assert res.total_pnl == pytest.approx(2 * 50 * (443.25 - 440.0) - 2 * 0.25 * 50)
