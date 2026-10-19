"""Implied-vol surfaces from option settlements.

option_settlements (from an exchange file, DataMine or a vendor export, conformed with
data.conform) and the same day's futures settlements give, for each futures contract with
listed options, Black-76 implied vols at every strike and an SVI smile fitted to them:

    1. forward = the underlying futures' settle that day (options on futures);
    2. out-of-the-money quotes only by default (calls at or above the forward, puts below):
       in-the-money settles add the intrinsic value's noise and no information;
    3. premiums at or below `min_price` are dropped (a settle of one tick has no vol in it);
    4. implied vols by Black-76 (engines.implied_vols), quotes no vol fits dropped;
    5. one SVI slice per option expiry (VolSurface.calibrate), arbitrage checks available.

Listed energy options are American, but on futures the early-exercise premium of an
out-of-the-money option is small, so Black-76 vols of OTM settles are the market convention.

with_surfaces puts the surfaces into a Market, keyed by contract code (and the root's own name
for its front contract), so every engine reads the smile.
"""

from dataclasses import dataclass, replace
from datetime import date

import polars as pl

from ..core.schemas import validate
from .engines.black import implied_vols
from .market import Market
from .vol import VolSurface


@dataclass(frozen=True, eq=False)
class SettlementSurfaces:
    surfaces: dict[str, VolSurface]  # by underlying futures code
    quotes: pl.DataFrame  # the quotes used: underlying, expiry, strike, kind, price, forward, vol


def surfaces_from_settlements(
    options: pl.DataFrame,
    futures: pl.DataFrame,
    asof: date,
    root: str,
    rate: float,
    otm_only: bool = True,
    min_price: float = 0.0,
    min_quotes: int = 5,
) -> SettlementSurfaces:
    """Surfaces for every `root` futures contract with at least `min_quotes` usable options on
    `asof` (see the module docstring for the steps)."""
    opts = validate(options, "option_settlements").filter(
        (pl.col("root") == root) & (pl.col("trade_date") == asof) & (pl.col("expiry") > asof)
    )
    fut = validate(futures, "futures_settlements").filter(
        (pl.col("root") == root) & (pl.col("trade_date") == asof)
    )
    if opts.is_empty():
        raise ValueError(f"no {root} option settlements on {asof}")
    forwards = fut.select(pl.col("contract").alias("underlying"), pl.col("settle").alias("forward"))
    q = opts.join(forwards, on="underlying", how="inner")
    missing = sorted(set(opts["underlying"]) - set(q["underlying"]))
    if missing:
        raise ValueError(f"no futures settle on {asof} for the options' underlyings {missing}")
    q = q.filter(pl.col("settle") > min_price)
    if otm_only:
        q = q.filter(
            ((pl.col("kind") == "call") & (pl.col("strike") >= pl.col("forward")))
            | ((pl.col("kind") == "put") & (pl.col("strike") < pl.col("forward")))
        )
    q = implied_vols(q.rename({"settle": "price"}), asof, rate).drop_nulls("vol")
    surfaces: dict[str, VolSurface] = {}
    for (code,), g in q.group_by("underlying", maintain_order=True):
        try:
            surfaces[str(code)] = VolSurface.calibrate(asof, g, min_quotes=min_quotes)
        except ValueError:
            continue  # too few quotes on every expiry of this contract
    if not surfaces:
        raise ValueError(f"no {root} contract has {min_quotes} usable option quotes on {asof}")
    cols = ["underlying", "expiry", "strike", "kind", "price", "forward", "vol"]
    return SettlementSurfaces(surfaces, q.select(cols).sort("underlying", "expiry", "strike"))


def with_surfaces(market: Market, root: str, surfaces: dict[str, VolSurface]) -> Market:
    """`market` with the surfaces by contract code; the root's own name gets its front
    contract's (the first curve label with a surface), as cq.market keys forwards."""
    merged = {**market.surfaces, **surfaces}
    if root in market.curves:
        front = next((lab for lab in market.curves[root].labels if lab in surfaces), None)
        if front is not None:
            merged[root] = surfaces[front]
    return replace(market, surfaces=merged)
