"""Risk limits: measure a book against named limits and flag warnings and breaches.

Measures (US dollars, positions converted with Market.fx):
    delta     net dollar delta (sum of bucket dollar deltas: the PnL of a 100% move, to first
              order) of the underlyings in scope;
    gross     gross dollar delta: the sum of absolute bucket dollar deltas (a calendar spread
              counts both legs);
    vega      PnL of a one-point (0.01) rise in every in-scope vol;
    var       historical VaR at `alpha` from a returns frame (log returns by underlying name);
    notional  sum of |q x price| (value for options), a gross size measure.

A limit's scope is a root ("CL": the root and every contract on its curve), a book, or None (all
of it). Usage is compared in absolute value with the limit; status is "breach" above it, "warn"
from warn_at x limit, else "ok".
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import polars as pl

from ..pricing.market import Market
from ..risk.tenor import bucket_deltas
from ..risk.var import Position, historical_var, portfolio_value
from .blotter import Blotter

Measure = Literal["delta", "gross", "vega", "var", "notional"]
VOL_POINT = 0.01


@dataclass(frozen=True)
class Limit:
    name: str
    measure: Measure
    limit: float
    root: str | None = None  # underlying root in scope ("CL"), None for all
    book: str | None = None  # book in scope, None for all
    warn_at: float = 0.8
    alpha: float = 0.99  # for var

    def __post_init__(self) -> None:
        if self.measure not in ("delta", "gross", "vega", "var", "notional"):
            raise ValueError(f"unknown measure {self.measure!r}")
        if self.limit <= 0 or not 0 < self.warn_at <= 1:
            raise ValueError("limit must be positive and warn_at in (0, 1]")


def root_of(name: str, market: Market) -> str:
    """The root an underlying belongs to: itself if it has a curve, else the curve listing it
    as a contract ("CLM24" -> "CL"), else the name itself."""
    if name in market.curves:
        return name
    return next((r for r, c in market.curves.items() if name in c.labels), name)


def _in_scope(positions: Sequence[Position], market: Market, root: str | None) -> list[Position]:
    if root is None:
        return list(positions)
    return [p for p in positions if any(root_of(u, market) == root for u in p.product.underlyings)]


def measure(
    positions: Sequence[Position],
    market: Market,
    what: Measure,
    root: str | None = None,
    returns: pl.DataFrame | None = None,
    alpha: float = 0.99,
) -> float:
    """One measure for the positions (those touching `root`, if given)."""
    pos = _in_scope(positions, market, root)
    if not pos:
        return 0.0
    if what in ("delta", "gross"):
        b = bucket_deltas(pos, market)
        if root is not None:
            b = b.filter(pl.col("underlying").map_elements(lambda u: root_of(u, market), pl.String) == root)
        col = pl.col("dollar_delta") if what == "delta" else pl.col("dollar_delta").abs()
        return float(b.select(col.sum()).item())
    if what == "vega":
        names = {u for p in pos for u in p.product.underlyings}
        names = {n for n in names if n in market.vols or n in market.surfaces}
        up, down = market, market
        for n in sorted(names):
            up, down = up.bumped(vol=(n, VOL_POINT)), down.bumped(vol=(n, -VOL_POINT))
        return (portfolio_value(pos, up) - portfolio_value(pos, down)) / 2
    if what == "notional":
        return sum(
            abs(p.quantity * p.engine.price(p.product, market) * market.fx_rate(p.currency)) for p in pos
        )
    if returns is None:
        raise ValueError("a var limit needs returns")
    return historical_var(pos, market, returns, alpha).var


def limit_report(
    blotter: Blotter, market: Market, limits: Sequence[Limit], returns: pl.DataFrame | None = None
) -> pl.DataFrame:
    """name, measure, root, book, usage, limit, utilisation (|usage| / limit), status."""
    rows = []
    for lim in limits:
        pos = blotter.positions(market.asof, lim.book)
        usage = measure(pos, market, lim.measure, lim.root, returns, lim.alpha)
        util = abs(usage) / lim.limit
        status = "breach" if util > 1 else "warn" if util >= lim.warn_at else "ok"
        rows.append({"name": lim.name, "measure": lim.measure, "root": lim.root, "book": lim.book,
                     "usage": usage, "limit": lim.limit, "utilisation": util, "status": status})  # fmt: skip
    schema = {"name": pl.String, "measure": pl.String, "root": pl.String, "book": pl.String,
              "usage": pl.Float64, "limit": pl.Float64, "utilisation": pl.Float64,
              "status": pl.String}  # fmt: skip
    return pl.DataFrame(rows, schema=schema)
