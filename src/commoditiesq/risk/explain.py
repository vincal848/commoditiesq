"""PnL explain: split the change in a book's value between two markets into its sources.

For each position, from the start market:
    delta       sum over delivery buckets of delta_b x the bucket's price move (the flat forward
                and each curve period are buckets, as in bucket_deltas), so curve twists are
                attributed tenor by tenor;
    gamma       1/2 gamma x (move of the underlying's level)^2, per underlying;
    vega        vega x (change of the underlying's flat vol), per underlying;
    cross       second-order cross terms: vanna (dF x dvol), volga (1/2 dvol^2), cross-gamma
                between two underlyings (spreads), and charm (delta changing as time passes,
                times dF), all by finite differences at the start market;
    theta       full revaluation with only the date moved to the end market's;
    rates       full revaluation with only the rate and discount curve changed;
    fx          for a position in another currency, its end value times the change of the
                dollar rate, q v1 (fx1 - fx0); the other components are converted at fx0, so
                the split of the dollar PnL is exact;
    unexplained actual PnL minus the sum of the above: cross terms, higher orders, surface
                moves and anything the Greeks miss. A large one means the risk is incomplete.
"""

from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np
import polars as pl

from ..pricing import greeks as bump_greeks
from ..pricing.market import Market
from .tenor import FLAT, bucket_deltas
from .var import Position

COMPONENTS = ("delta", "gamma", "vega", "cross", "theta", "rates", "fx", "unexplained")
REL_BUMP = 1e-3  # forward bump for the second-order terms, relative to the level
VOL_BUMP = 1e-3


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


def _cross(engine: Any, product: Any, start: Market, end: Market, aged: Market) -> float:
    """Vanna, volga, cross-gamma and charm, from mixed central differences at `start`."""
    names = list(product.underlyings)

    def value(m: Market) -> float:
        return float(engine.price(product, m))

    def fwd(m: Market, name: str, h: float) -> Market:
        return m.bumped(forward=(name, h))

    def vol(m: Market, name: str, k: float) -> Market:
        return m.bumped(vol=(name, k))

    h = {n: REL_BUMP * (abs(start.level(n)) or 1.0) for n in names}
    dF = {n: end.level(n) - start.level(n) for n in names}
    dv = {n: float(end.vols[n]) - float(start.vols[n]) for n in names if n in start.vols and n in end.vols}
    total = 0.0
    for n in names:
        hn, k = h[n], VOL_BUMP
        if n in dv:
            vanna = (
                value(vol(fwd(start, n, hn), n, k))
                - value(vol(fwd(start, n, hn), n, -k))
                - value(vol(fwd(start, n, -hn), n, k))
                + value(vol(fwd(start, n, -hn), n, -k))
            ) / (4 * hn * k)
            volga = (value(vol(start, n, k)) - 2 * value(start) + value(vol(start, n, -k))) / (k * k)
            total += vanna * dF[n] * dv[n] + 0.5 * volga * dv[n] ** 2
        delta_now = (value(fwd(start, n, hn)) - value(fwd(start, n, -hn))) / (2 * hn)
        delta_later = (value(fwd(aged, n, hn)) - value(fwd(aged, n, -hn))) / (2 * hn)
        total += (delta_later - delta_now) * dF[n]  # charm
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ha, hb = h[a], h[b]
            cross_gamma = (
                value(fwd(fwd(start, a, ha), b, hb))
                - value(fwd(fwd(start, a, ha), b, -hb))
                - value(fwd(fwd(start, a, -ha), b, hb))
                + value(fwd(fwd(start, a, -ha), b, -hb))
            ) / (4 * ha * hb)
            total += cross_gamma * dF[a] * dF[b]
    return total


def pnl_explain(positions: Sequence[Position], start: Market, end: Market) -> pl.DataFrame:
    """PnL of each position from `start` to `end`, by component: position, component, pnl.
    Amounts are in US dollars (positions in other currencies converted with Market.fx).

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
        cross = _cross(engine, product, start, end, aged)
        rerated = replace(start, rate=end.rate, discount_curve=end.discount_curve)
        rates = engine.price(product, rerated) - v0
        fx0, fx1 = start.fx_rate(pos.currency), end.fx_rate(pos.currency)
        local = {"delta": delta, "gamma": gamma, "vega": vega, "cross": cross, "theta": theta, "rates": rates}
        parts = {k: v * fx0 for k, v in local.items()}
        parts["fx"] = v1 * (fx1 - fx0)
        actual = v1 * fx1 - v0 * fx0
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
