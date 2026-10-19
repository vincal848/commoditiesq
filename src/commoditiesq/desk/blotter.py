"""A trade blotter and the daily mark-to-market report.

A Trade records what was done: the product, the quantity (the multiplier of the quoted price,
as in Position: barrels for CL; `contracts` converts from lots), the price paid per unit (the
traded futures price, or the option premium), its currency and book. The blotter turns trades into
positions as of a date, and mtm_report marks them:

    value       q x engine price, in US dollars (Market.fx);
    cost        q x traded price, at the same fx (the cost basis in the trade's currency,
                reported at today's rate);
    unrealized  value - cost (for a future, q (F - traded price), the variation margin
                received to date);
    day_pnl     unrealized now minus at the previous market, for trades already on then, and
                all of it for trades done since.

Trades are positions to the end of their life: closing a position is a trade the other way.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl

from ..instruments.products import SPECS
from ..pricing.engines import Engine
from ..pricing.market import Market
from ..quick import default_engine
from ..risk.var import Position


def contracts(root: str, lots: float) -> float:
    """The quantity for `lots` futures contracts of `root`: lots x point value, the multiplier
    that turns its quoted price into money (3 CL = 3,000; 2 corn, quoted in cents, = 2 x 50).
    Give the trade the contract's currency (ContractSpec.currency: GBP for NBP)."""
    return lots * SPECS[root].point_value


@dataclass(frozen=True)
class Trade:
    trade_id: str
    trade_date: date
    product: Any
    quantity: float
    price: float  # per unit, in `currency`: the futures price traded, or the option premium
    currency: str = "USD"
    book: str = "default"
    engine: Engine | None = None  # None: the cq.price default for the product

    def position(self) -> Position:
        engine = self.engine if self.engine is not None else default_engine(self.product)
        return Position(self.product, engine, self.quantity, self.currency)


@dataclass
class Blotter:
    trades: list[Trade]

    def __init__(self, trades: Iterable[Trade] = ()) -> None:
        self.trades = []
        for t in trades:
            self.add(t)

    def add(self, trade: Trade) -> None:
        if any(t.trade_id == trade.trade_id for t in self.trades):
            raise ValueError(f"duplicate trade_id {trade.trade_id!r}")
        self.trades.append(trade)

    def live(self, asof: date, book: str | None = None) -> list[Trade]:
        """Trades done on or before asof (in a book, if given)."""
        return [t for t in self.trades if t.trade_date <= asof and (book is None or t.book == book)]

    def positions(self, asof: date, book: str | None = None) -> list[Position]:
        return [t.position() for t in self.live(asof, book)]

    @property
    def books(self) -> list[str]:
        return sorted({t.book for t in self.trades})


def _label(product: Any) -> str:
    names = "/".join(product.underlyings)
    extra = [str(getattr(product, k)) for k in ("strike", "expiry", "kind") if hasattr(product, k)]
    return f"{type(product).__name__}({names}{', ' if extra else ''}{', '.join(extra)})"


def _marks(trades: Sequence[Trade], market: Market) -> list[tuple[float, float]]:
    out = []
    for t in trades:
        p = t.position()
        fx = market.fx_rate(t.currency)
        out.append((t.quantity * p.engine.price(t.product, market) * fx, t.quantity * t.price * fx))
    return out


def mtm_report(blotter: Blotter, market: Market, previous: Market | None = None) -> pl.DataFrame:
    """One row per live trade: book, trade_id, trade_date, product, quantity, currency, value,
    cost, unrealized and day_pnl (all US dollars; day_pnl null without a previous market)."""
    trades = blotter.live(market.asof)
    now = _marks(trades, market)
    before: dict[str, float] = {}
    if previous is not None:
        if previous.asof > market.asof:
            raise ValueError("the previous market is after this one")
        old = blotter.live(previous.asof)
        before = {t.trade_id: v - c for t, (v, c) in zip(old, _marks(old, previous), strict=True)}
    rows = []
    for t, (value, cost) in zip(trades, now, strict=True):
        unreal = value - cost
        day = None if previous is None else unreal - before.get(t.trade_id, 0.0)
        rows.append({"book": t.book, "trade_id": t.trade_id, "trade_date": t.trade_date,
                     "product": _label(t.product), "quantity": t.quantity, "currency": t.currency,
                     "value": value, "cost": cost, "unrealized": unreal, "day_pnl": day})  # fmt: skip
    schema = {"book": pl.String, "trade_id": pl.String, "trade_date": pl.Date, "product": pl.String,
              "quantity": pl.Float64, "currency": pl.String, "value": pl.Float64, "cost": pl.Float64,
              "unrealized": pl.Float64, "day_pnl": pl.Float64}  # fmt: skip
    return pl.DataFrame(rows, schema=schema).sort("book", "trade_id")


def book_summary(report: pl.DataFrame) -> pl.DataFrame:
    """mtm_report totals by book, and a TOTAL row."""
    cols = ["value", "cost", "unrealized", "day_pnl"]
    by = report.group_by("book").agg(pl.len().alias("trades"), *(pl.col(c).sum() for c in cols)).sort("book")
    total = report.select(pl.lit("TOTAL").alias("book"), pl.len().cast(pl.UInt32).alias("trades"),
                          *(pl.col(c).sum() for c in cols))  # fmt: skip
    return pl.concat([by.with_columns(pl.col("trades").cast(pl.UInt32)), total])
