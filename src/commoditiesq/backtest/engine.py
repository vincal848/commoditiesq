"""Point-in-time backtest engine.

Every row in the library carries available_utc, the moment it became public.
PointInTime.view(t) returns exactly the rows with available_utc <= t, so a
strategy cannot see the future through the data it is given. Orders fill at
the first price that was both formed at or after the decision (observed_utc)
and published strictly after it (available_utc): a strategy never trades at a
price it could already see, nor at one set before it decided but published late
(a 14:30 settle published at 17:00 cannot fill a 16:00 order).
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt
import polars as pl

F64 = npt.NDArray[np.float64]
View = dict[str, pl.DataFrame]
Strategy = Callable[[datetime, View], Mapping[str, float]]


class PointInTime:
    """Datasets indexed by publication time."""

    def __init__(self, data: Mapping[str, pl.DataFrame]) -> None:
        for name, frame in data.items():
            if "available_utc" not in frame.columns:
                raise ValueError(f"{name}: every dataset needs an available_utc column")
        self._data = {name: frame.sort("available_utc") for name, frame in data.items()}

    def view(self, t: datetime) -> View:
        """Every dataset as it stood at t: the rows published at or before t."""
        out = {}
        for name, frame in self._data.items():
            n = frame["available_utc"].search_sorted(t, side="right")
            out[name] = frame.head(int(n))
        return out


def max_drawdown(equity: F64) -> float:
    """Largest fall from a running peak."""
    e = np.asarray(equity, dtype=np.float64)
    return float((np.maximum.accumulate(e) - e).max()) if e.size else 0.0


@dataclass(frozen=True, eq=False)
class BacktestResult:
    trades: pl.DataFrame  # decision_utc, exec_utc, asset, qty, price, cost
    equity: pl.DataFrame  # available_utc, equity (marked at every price update)
    unfilled: pl.DataFrame  # decision_utc, asset, qty: orders with no later price to fill at

    @property
    def total_pnl(self) -> float:
        return float(self.equity["equity"][-1]) if self.equity.height else 0.0

    @property
    def turnover(self) -> float:
        return float(self.trades["qty"].abs().sum())

    @property
    def max_drawdown(self) -> float:
        return max_drawdown(self.equity["equity"].to_numpy())

    def sharpe(self, periods_per_year: float = 252.0) -> float:
        """Annualized mean over standard deviation of equity changes between marks."""
        changes = np.diff(self.equity["equity"].to_numpy())
        sd = changes.std(ddof=1) if changes.size > 1 else 0.0
        return float(changes.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else 0.0


def run(
    strategy: Strategy,
    data: PointInTime,
    prices: pl.DataFrame,
    decision_times: Sequence[datetime],
    cost_per_unit: float = 0.0,
    observed: str | None = "observed_utc",
) -> BacktestResult:
    """Run `strategy` at each decision time.

    prices: available_utc, asset, price and the `observed` column, the moment
    each price was formed (a settlement's close, a trade's time). The strategy
    gets (t, view) with the view also holding prices as published by t, and
    returns target positions for the assets it wants to change. Each change
    fills at the asset's first price with observed >= t and available_utc > t;
    with no such price the order goes to result.unfilled and the position is
    left unchanged. Pass observed=None only when prices are published the
    moment they form (then available_utc stands in for both).
    """
    if observed is not None and observed not in prices.columns:
        raise ValueError(
            f"prices need an {observed!r} column (when each price was formed), or pass "
            "observed=None if prices are published the instant they form"
        )
    prices = prices.sort("available_utc")
    pit_prices = PointInTime({"prices": prices})
    by_asset = {asset: frame for (asset,), frame in prices.group_by("asset")}
    positions: dict[str, float] = {}
    fills, missed = [], []
    for t in sorted(decision_times):
        view = {**data.view(t), **pit_prices.view(t)}
        for asset, target in strategy(t, view).items():
            qty = float(target) - positions.get(asset, 0.0)
            if qty == 0 or asset not in by_asset:
                continue
            eligible = pl.col("available_utc") > t
            if observed is not None:
                eligible &= pl.col(observed) >= t
            later = by_asset[asset].filter(eligible)
            if later.is_empty():
                missed.append({"decision_utc": t, "asset": asset, "qty": qty})
                continue
            fills.append(
                {
                    "decision_utc": t,
                    "exec_utc": later["available_utc"][0],
                    "asset": asset,
                    "qty": qty,
                    "price": float(later["price"][0]),
                    "cost": abs(qty) * cost_per_unit,
                }
            )
            positions[asset] = float(target)

    trades = pl.DataFrame(
        fills,
        schema={
            "decision_utc": pl.Datetime("us", "UTC"),
            "exec_utc": pl.Datetime("us", "UTC"),
            "asset": pl.String,
            "qty": pl.Float64,
            "price": pl.Float64,
            "cost": pl.Float64,
        },
    )
    unfilled = pl.DataFrame(
        missed, schema={"decision_utc": pl.Datetime("us", "UTC"), "asset": pl.String, "qty": pl.Float64}
    )
    return BacktestResult(trades, _mark_to_market(prices, trades), unfilled)


def _mark_to_market(prices: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Equity (cash + positions at last price) after every price update, trades applied at their fills."""
    pending = trades.sort("exec_utc").iter_rows(named=True)
    nxt = next(pending, None)
    cash = 0.0
    pos: dict[str, float] = {}
    last: dict[str, float] = {}
    stamps, equity = [], []
    for ts, asset, price in prices.select("available_utc", "asset", "price").iter_rows():
        while nxt is not None and nxt["exec_utc"] <= ts:
            pos[nxt["asset"]] = pos.get(nxt["asset"], 0.0) + nxt["qty"]
            cash -= nxt["qty"] * nxt["price"] + nxt["cost"]
            nxt = next(pending, None)
        last[asset] = price
        stamps.append(ts)
        equity.append(cash + sum(q * last.get(a, 0.0) for a, q in pos.items()))
    return pl.DataFrame(
        {"available_utc": stamps, "equity": equity},
        schema={"available_utc": pl.Datetime("us", "UTC"), "equity": pl.Float64},
    )
