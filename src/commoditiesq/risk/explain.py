"""PnL explain: split the change in a book's value between two markets into its sources.

For each position, from the start market:
    delta       sum over delivery buckets of delta_b x the bucket's price move (the flat forward
                and each curve period are buckets, as in bucket_deltas), so curve twists are
                attributed tenor by tenor;
    gamma       1/2 gamma x (move of the underlying's level)^2, per underlying;
    vega        vega x (change of the underlying's flat vol), per underlying;
    theta       full revaluation with only the date moved to the end market's;
    rates       full revaluation with only the rate and discount curve changed;
    unexplained actual PnL minus the sum of the above: cross terms, higher orders, surface
                moves and anything the Greeks miss. A large one means the risk is incomplete.
"""

from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise

import numpy as np
import polars as pl

from ..pricing import greeks as bump_greeks
from ..pricing.market import Market
from .tenor import FLAT, bucket_deltas
from .var import Position

COMPONENTS = ("delta", "gamma", "vega", "theta", "rates", "unexplained")


def _bucket_moves(start: Market, end: Market, buckets: pl.DataFrame) -> np.ndarray:
    moves = []
    for name, label, s in buckets.select("underlying", "label", "delivery_start").iter_rows():
        if label == FLAT:
            if name not in end.forwards:
                raise KeyError(f"the end market has no forward for {name!r}")
            moves.append(float(end.forwards[name]) - float(start.forwards[name]))
            continue
        if name not in end.curves:
            raise KeyError(f"the end market has no curve for {name!r}")
        c0, c1 = start.curves[name], end.curves[name]
        k0 = [i for i, d in enumerate(c0.delivery_start.astype("datetime64[D]").astype(object)) if d == s]
        k1 = [i for i, d in enumerate(c1.delivery_start.astype("datetime64[D]").astype(object)) if d == s]
        if not k1:
            raise KeyError(f"the end market's {name} curve has no period starting {s} (rolled off?)")
        moves.append(float(c1.price[k1[0]]) - float(c0.price[k0[0]]))
    return np.array(moves, dtype=np.float64)


def pnl_explain(positions: Sequence[Position], start: Market, end: Market) -> pl.DataFrame:
    """PnL of each position from `start` to `end`, by component: position, component, pnl.

    Rows for every position and component in COMPONENTS, plus "actual" (end value minus start
    value). The components of a position add up to its actual PnL exactly.
    """
    if end.asof < start.asof:
        raise ValueError("the end market is before the start market")
    rows: list[dict[str, object]] = []
    for idx, pos in enumerate(positions):
        q, engine, product = pos.quantity, pos.engine, pos.product
        v0 = engine.price(product, start)
        v1 = engine.price(product, end)
        buckets = bucket_deltas([Position(product, engine, 1.0)], start)
        delta = float(buckets["delta"].to_numpy() @ _bucket_moves(start, end, buckets))
        g = bump_greeks(engine, product, start)
        names = list(product.underlyings)
        gamma = vega = 0.0
        for name in names:
            suffix = "" if len(names) == 1 else f"_{name}"
            dF = end.level(name) - start.level(name)
            gamma += 0.5 * g[f"gamma{suffix}"] * dF * dF
            if name in start.vols and name in end.vols:
                vega += g[f"vega{suffix}"] * (float(end.vols[name]) - float(start.vols[name]))
        aged = replace(start, asof=end.asof)
        theta = engine.price(product, aged) - v0
        rerated = replace(start, rate=end.rate, discount_curve=end.discount_curve)
        rates = engine.price(product, rerated) - v0
        actual = v1 - v0
        parts = {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rates": rates}
        parts["unexplained"] = actual - sum(parts.values())
        for component, value in [*parts.items(), ("actual", actual)]:
            rows.append({"position": idx, "component": component, "pnl": q * value})
    return pl.DataFrame(rows, schema={"position": pl.Int64, "component": pl.String, "pnl": pl.Float64})


def explain_summary(explained: pl.DataFrame) -> pl.DataFrame:
    """Book totals by component (summing pnl_explain's rows over positions), in component order."""
    order = {c: i for i, c in enumerate((*COMPONENTS, "actual"))}
    return (
        explained.group_by("component")
        .agg(pl.col("pnl").sum())
        .with_columns(pl.col("component").replace_strict(order).alias("_o"))
        .sort("_o")
        .drop("_o")
    )


def explain_series(positions: Sequence[Position], markets: Sequence[Market]) -> pl.DataFrame:
    """Day-by-day book explain over consecutive markets: asof (end day), component, pnl."""
    frames = []
    for a, b in pairwise(markets):
        s = explain_summary(pnl_explain(positions, a, b)).with_columns(pl.lit(b.asof).alias("asof"))
        frames.append(s.select("asof", "component", "pnl"))
    if not frames:
        return pl.DataFrame(schema={"asof": pl.Date, "component": pl.String, "pnl": pl.Float64})
    return pl.concat(frames)
