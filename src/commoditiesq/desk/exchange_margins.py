"""Exchange margins from the exchange's own rate table.

Clearing houses publish the performance bond per contract for each product and range of
delivery months (CME Group publishes them on its margins pages and in its risk parameter
files). Loaded into the exchange_margins dataset (data.conform), they give

    outright_margins   each futures position's requirement: contracts x the rate for its
                       delivery month (no spread credits: the exchange publishes those
                       separately, and the outright sum is the conservative number);
    implied_scan_ranges
                       the price move a rate covers, rate / (point value x price), per root:
                       the price_scan input span_margin needs, so its scenario grid is scaled
                       to the exchange's numbers rather than to history.
"""

from collections.abc import Sequence
from datetime import date

import polars as pl

from ..core.schemas import validate
from ..instruments.products import SPECS
from ..instruments.tickers import parse_ticker
from ..pricing.market import Market
from ..risk.var import Position
from .limits import root_of


def _rates(table: pl.DataFrame, asof: date) -> pl.DataFrame:
    """Every rate effective on or before asof (a later notice overrides only the months it covers)."""
    rows = validate(table, "exchange_margins").filter(pl.col("effective_date") <= asof)
    if rows.is_empty():
        raise ValueError(f"no margin rates effective on or before {asof}")
    return rows


def _rate(rates: pl.DataFrame, root: str, month: date, column: str) -> float:
    """The rate for `month` from the latest notice covering it (the higher, if that notice has
    overlapping ranges)."""
    hit = rates.filter(
        (pl.col("root") == root) & (pl.col("start_month") <= month) & (pl.col("end_month") >= month)
    )
    if hit.is_empty():
        raise KeyError(f"no {root} margin rate covers {month:%Y-%m}")
    latest = hit.filter(pl.col("effective_date") == pl.col("effective_date").max())
    return float(latest[column].to_numpy().max())


def outright_margins(
    positions: Sequence[Position], market: Market, table: pl.DataFrame, initial: bool = True
) -> pl.DataFrame:
    """underlying, root, contracts, rate, margin for each futures position (products with a
    strike or more than one underlying raise: margin options and spreads with span_margin)."""
    rates = _rates(table, market.asof)
    column = "initial" if initial else "maintenance"
    rows = []
    for p in positions:
        names = p.product.underlyings
        if len(names) != 1 or hasattr(p.product, "strike"):
            raise ValueError(f"{p.product} is not an outright future")
        name = names[0]
        root = root_of(name, market)
        month = _delivery_month(name, root, market)
        lots = abs(p.quantity) / SPECS[root].point_value
        rate = _rate(rates, root, month, column)
        rows.append(
            {"underlying": name, "root": root, "contracts": lots, "rate": rate, "margin": lots * rate}
        )
    return pl.DataFrame(
        rows,
        schema={"underlying": pl.String, "root": pl.String, "contracts": pl.Float64, "rate": pl.Float64,
                "margin": pl.Float64},
    )  # fmt: skip


def _delivery_month(name: str, root: str, market: Market) -> date:
    """The delivery month of a contract code; a bare root is its front contract."""
    if name == root:
        curve = market.curves.get(root)
        if curve is None:
            raise KeyError(f"no curve for {root}: cannot tell which month its front contract is")
        name = curve.labels[0]
    t = parse_ticker(name, asof=market.asof)
    if t.year is None or t.month is None:
        raise ValueError(f"{name} is not a contract code")
    return date(t.year, t.month, 1)


def implied_scan_ranges(
    table: pl.DataFrame, market: Market, roots: Sequence[str], initial: bool = False
) -> dict[str, float]:
    """The price move (fraction of the front price) each root's front-month rate covers:
    rate / (point value x price). Maintenance rates by default (the risk number; initial adds
    the exchange's buffer on top)."""
    rates = _rates(table, market.asof)
    out = {}
    for root in roots:
        month = _delivery_month(root, root, market)
        rate = _rate(rates, root, month, "initial" if initial else "maintenance")
        out[root] = rate / (SPECS[root].point_value * abs(market.forward(root)))
    return out
