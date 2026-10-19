"""Futures backtest with contract mechanics: whole contracts, rolls, costs, margin and interest.

The strategy targets a number of contracts per root ({"CL": 3}). The engine holds the
nearest contract until its roll day (roll_offset business days before expiry), then rolls
into the next one at that day's settles. Orders fill at the first settle of the held
contract formed at or after the decision and published after it, as in backtest.run. Each
side pays a commission plus slippage in ticks. Equity starts at `capital`, is marked at each
day's settles and earns `cash_rate` on the previous day's equity; initial margin
(margin_rate x notional) is compared with equity every day and breaches are reported.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import numpy.typing as npt
import polars as pl

from ..instruments.contract import ContractSpec
from ..instruments.products import SPECS
from .engine import PointInTime, Strategy, max_drawdown

DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class FuturesCosts:
    """Per contract, per side: a commission (in the contract's currency) and slippage in ticks.
    Values use ContractSpec.point_value, so contracts quoted in cents or pence come out in
    dollars or pounds."""

    commission: float = 0.0
    slippage_ticks: float = 0.0

    def per_side(self, spec: ContractSpec) -> float:
        return self.commission + self.slippage_ticks * spec.tick * spec.point_value


@dataclass(frozen=True, eq=False)
class FuturesResult:
    trades: pl.DataFrame  # decision_utc, trade_date, root, contract, qty, price, cost, reason
    equity: pl.DataFrame  # trade_date, equity, margin, interest
    capital: float

    @property
    def total_pnl(self) -> float:
        return float(self.equity["equity"][-1]) - self.capital if self.equity.height else 0.0

    @property
    def costs(self) -> float:
        return float(self.trades["cost"].sum())

    @property
    def contracts_traded(self) -> int:
        return int(self.trades["qty"].abs().sum())

    @property
    def margin_breaches(self) -> pl.DataFrame:
        """Days on which initial margin exceeded equity."""
        return self.equity.filter(pl.col("margin") > pl.col("equity"))

    @property
    def max_drawdown(self) -> float:
        return max_drawdown(self.equity["equity"].to_numpy())

    def returns(self) -> npt.NDArray[np.float64]:
        e = self.equity["equity"].to_numpy().astype(np.float64)
        return np.asarray(np.diff(e) / e[:-1], dtype=np.float64)

    def sharpe(self, periods_per_year: float = 252.0) -> float:
        """Annualized Sharpe of daily returns on equity (excess of nothing: interest is in them)."""
        r = self.returns()
        sd = r.std(ddof=1) if r.size > 1 else 0.0
        return float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else 0.0


def run_futures(
    strategy: Strategy,
    data: PointInTime,
    settles: pl.DataFrame,
    decision_times: Sequence[datetime],
    capital: float,
    roll_offset: int = 5,
    costs: FuturesCosts = FuturesCosts(),  # noqa: B008 (immutable)
    margin_rate: float = 0.0,
    cash_rate: float = 0.0,
) -> FuturesResult:
    """Run `strategy` on futures settlements.

    settles: futures_settlements rows (trade_date, root, contract, delivery_start, settle,
    available_utc) plus observed_utc, when each settle was formed. The strategy gets
    (t, view) like backtest.run, the view also holding `settles` as published by t, and
    returns target contracts per root (rounded to whole contracts).
    """
    need = {"trade_date", "root", "contract", "delivery_start", "settle", "available_utc", "observed_utc"}
    if not need <= set(settles.columns):
        raise ValueError(f"settles need columns {sorted(need)}")
    if roll_offset < 0:
        raise ValueError("roll_offset must be >= 0")
    rows = settles.sort("trade_date", "delivery_start")
    roots = rows["root"].unique().to_list()
    missing = [r for r in roots if r not in SPECS]
    if missing:
        raise ValueError(f"no contract spec for {missing}")

    # Each contract's last day held, and the contracts of each root in delivery order.
    last_held: dict[str, date] = {}
    order: dict[str, list[str]] = {}
    for root, code, start in (
        rows.select("root", "contract", "delivery_start").unique().sort("delivery_start").iter_rows()
    ):
        spec = SPECS[root]
        last_held[code] = spec.calendar.add_business_days(
            spec.contract(start.year, start.month).expiry, -roll_offset
        )
        order.setdefault(root, []).append(code)
    settle: dict[tuple[date, str], tuple[float, datetime, datetime]] = {
        (d, c): (p, o, a)
        for d, c, p, o, a in rows.select(
            "trade_date", "contract", "settle", "observed_utc", "available_utc"
        ).iter_rows()
    }

    by_day: dict[date, dict[str, float]] = {}
    for (d, code), (p, _, _) in settle.items():
        by_day.setdefault(d, {})[code] = p

    def hold(root: str, day: date) -> str | None:
        """The contract of `root` to hold after `day`'s settle: the first whose last day is later."""
        return next((c for c in order[root] if last_held[c] > day and (day, c) in settle), None)

    # Decisions in order: the strategy sees only what was public at t.
    pit = PointInTime({"settles": rows})
    pending: list[tuple[datetime, dict[str, int]]] = []
    for t in sorted(decision_times):
        view = {**data.view(t), **pit.view(t)}
        targets = {r: round(float(q)) for r, q in strategy(t, view).items()}
        unknown = set(targets) - set(roots)
        if unknown:
            raise ValueError(f"strategy targets roots with no settles: {sorted(unknown)}")
        pending.append((t, targets))

    position: dict[str, tuple[str, int]] = {}  # root -> (contract, qty)
    mark: dict[str, float] = {}  # contract -> last settle
    cash = capital
    fills: list[dict[str, object]] = []
    days, equity_path, margin_path, interest_path = [], [], [], []
    prev_day: date | None = None
    prev_equity = capital

    def trade(t: datetime, day: date, root: str, code: str, qty: int, reason: str) -> None:
        nonlocal cash
        spec = SPECS[root]
        price = settle[(day, code)][0]
        cost = abs(qty) * costs.per_side(spec)
        cash -= qty * spec.point_value * price + cost
        fills.append({"decision_utc": t, "trade_date": day, "root": root, "contract": code, "qty": qty,
                      "price": price, "cost": cost, "reason": reason})  # fmt: skip

    for day in rows["trade_date"].unique().sort().to_list():
        interest = prev_equity * cash_rate * (day - prev_day).days / DAYS_PER_YEAR if prev_day else 0.0
        cash += interest
        for root in roots:
            code, qty = position.get(root, ("", 0))
            # Roll: the held contract has reached its last day; move into the next one at today's settles.
            if qty and last_held[code] <= day and (day, code) in settle:
                nxt = hold(root, day)
                if nxt is not None and nxt != code:
                    t = settle[(day, code)][1]
                    trade(t, day, root, code, -qty, "roll")
                    trade(t, day, root, nxt, qty, "roll")
                    position[root] = (nxt, qty)
        # Orders whose first eligible settle (formed at or after the decision) is today's.
        still: list[tuple[datetime, dict[str, int]]] = []
        for t, targets in pending:
            done = {}
            for root, target in targets.items():
                code, qty = position.get(root, ("", 0))
                want = code if qty else hold(root, day)
                if want is None or (day, want) not in settle:
                    done[root] = False
                    continue
                _, observed, available = settle[(day, want)]
                if not (observed >= t and available > t):
                    done[root] = False
                    continue
                if target != qty:
                    trade(t, day, root, want, target - qty, "signal")
                position[root] = (want, target) if target else ("", 0)
                done[root] = True
            left = {r: q for r, q in targets.items() if not done[r]}
            if left:
                still.append((t, left))
        pending = still
        mark.update(by_day[day])
        held = [(SPECS[r].point_value, c, q) for r, (c, q) in position.items() if q]
        margin = sum(abs(q) * size * abs(mark[c]) * margin_rate for size, c, q in held)
        equity = cash + sum(q * size * mark[c] for size, c, q in held)
        days.append(day)
        equity_path.append(equity)
        margin_path.append(margin)
        interest_path.append(interest)
        prev_day, prev_equity = day, equity

    trades = pl.DataFrame(
        fills,
        schema={
            "decision_utc": pl.Datetime("us", "UTC"),
            "trade_date": pl.Date,
            "root": pl.String,
            "contract": pl.String,
            "qty": pl.Int64,
            "price": pl.Float64,
            "cost": pl.Float64,
            "reason": pl.String,
        },
    )
    equity_frame = pl.DataFrame(
        {"trade_date": days, "equity": equity_path, "margin": margin_path, "interest": interest_path},
        schema={"trade_date": pl.Date, "equity": pl.Float64, "margin": pl.Float64, "interest": pl.Float64},
    )
    return FuturesResult(trades, equity_frame, capital)


def contracts_for(notional: Mapping[str, float], prices: Mapping[str, float]) -> dict[str, int]:
    """Whole contracts for a target notional per root at the given prices (rounded)."""
    return {r: round(n / (SPECS[r].point_value * prices[r])) for r, n in notional.items()}
