"""Initial margin estimate on the SPAN scenario grid.

CME's SPAN (CME Group, "SPAN Methodology Overview") revalues each combined commodity under 16
scenarios: the underlying unchanged, up and down 1/3, 2/3 and 3/3 of the price scan range, each
with volatility up and down by the vol scan range, plus two extreme moves of three price scan
ranges of which only 33% of the result counts. The largest loss is the scan risk. The
requirement per combined commodity is

    max(scan risk + intra-commodity spread charge - inter-commodity credit, short option minimum)

summed over combined commodities. Here a combined commodity is a root and the contracts on its
curve, moved together (so calendar spreads net in the scan; the intra-commodity charge, a rate
per spread leg the exchange publishes, puts the basis risk back). Scan ranges are inputs: the
exchange's own, or scan_range_from_history (a quantile of multi-day moves, as clearing houses
set them). Inter-commodity credits are left out (no credit is the conservative side).

This is an estimate for planning and what-if, not the exchange's number: CME publishes its own
risk parameter files and margins, which are what is charged.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from ..pricing.market import Market
from ..risk.var import Position, portfolio_value
from .limits import root_of

EXTREME_MULTIPLE = 3.0
EXTREME_COVER = 0.33


def span_scenarios() -> list[tuple[str, float, float, float]]:
    """The 16 SPAN scenarios: (label, price move in scan ranges, vol move in vol scan ranges,
    weight of the result)."""
    out = [("unchanged, vol up", 0.0, 1.0, 1.0), ("unchanged, vol down", 0.0, -1.0, 1.0)]
    for frac, word in ((1 / 3, "1/3"), (2 / 3, "2/3"), (1.0, "3/3")):
        for sign, way in ((1, "up"), (-1, "down")):
            for vol, vw in ((1.0, "vol up"), (-1.0, "vol down")):
                out.append((f"{way} {word}, {vw}", sign * frac, vol, 1.0))
    out.append((f"up {EXTREME_MULTIPLE:g}x extreme", EXTREME_MULTIPLE, 1.0, EXTREME_COVER))
    out.append((f"down {EXTREME_MULTIPLE:g}x extreme", -EXTREME_MULTIPLE, 1.0, EXTREME_COVER))
    return out


@dataclass(frozen=True, eq=False)
class MarginEstimate:
    total: float
    by_root: pl.DataFrame  # root, scan_risk, worst_scenario, spread_charge, short_option_min, requirement
    arrays: pl.DataFrame  # root, scenario, pnl (weighted): the risk arrays


def _moved(market: Market, root: str, names: Sequence[str], price_move: float, vol_move: float) -> Market:
    """Every forward and curve of the combined commodity scaled by (1 + price_move), and its
    vols shifted by vol_move (absolute)."""
    forwards = dict(market.forwards)
    curves = dict(market.curves)
    for n in names:
        if n in forwards:
            forwards[n] = float(forwards[n]) * (1 + price_move)
    if root in curves:
        curves[root] = replace(curves[root], price=curves[root].price * (1 + price_move))
    m = replace(market, forwards=forwards, curves=curves)
    for n in names:
        if n in m.vols or n in m.surfaces:
            m = m.bumped(vol=(n, vol_move))
    return m


def span_margin(
    positions: Sequence[Position],
    market: Market,
    price_scan: Mapping[str, float],
    vol_scan: Mapping[str, float] | None = None,
    spread_charge: Mapping[str, float] | None = None,
    short_option_minimum: Mapping[str, float] | None = None,
) -> MarginEstimate:
    """Margin by root on the SPAN grid.

    price_scan: the price scan range per root as a fraction of the price (0.12 is a 12% move).
    vol_scan: the vol scan range per root, absolute (0.05 is five vol points); default 0.
    spread_charge: US dollars per spread leg per root, charged on the smaller of the long and
    short quantities across the root's contract months (in contracts of quantity 1 x point
    value: pass it per unit of quantity). short_option_minimum: dollars per unit of short
    option quantity per root.
    """
    vol_scan = vol_scan or {}
    by_root: dict[str, list[Position]] = {}
    for p in positions:
        roots = {root_of(u, market) for u in p.product.underlyings}
        if len(roots) != 1:
            raise ValueError(f"{p.product} spans {sorted(roots)}: split cross-commodity spreads by leg")
        by_root.setdefault(roots.pop(), []).append(p)
    missing = sorted(set(by_root) - set(price_scan))
    if missing:
        raise KeyError(f"no price scan range for {missing}")

    rows, arrays = [], []
    for root, pos in sorted(by_root.items()):
        listed = market.curves[root].labels if root in market.curves else ()
        names = sorted({u for p in pos for u in p.product.underlyings} | {root} | set(listed))
        base = portfolio_value(pos, market)
        worst, worst_label = 0.0, "none"
        for label, dp, dv, weight in span_scenarios():
            moved = _moved(market, root, names, dp * price_scan[root], dv * vol_scan.get(root, 0.0))
            pnl = weight * (portfolio_value(pos, moved) - base)
            arrays.append({"root": root, "scenario": label, "pnl": pnl})
            if -pnl > worst:
                worst, worst_label = -pnl, label
        legs = _spread_legs(pos, market, root)
        charge = (spread_charge or {}).get(root, 0.0) * legs
        shorts = sum(-p.quantity for p in pos if p.quantity < 0 and _is_option(p.product))
        som = (short_option_minimum or {}).get(root, 0.0) * shorts
        req = max(worst + charge, som)
        rows.append({"root": root, "scan_risk": worst, "worst_scenario": worst_label, "spread_charge": charge,
                     "short_option_min": som, "requirement": req})  # fmt: skip
    table = pl.DataFrame(
        rows,
        schema={"root": pl.String, "scan_risk": pl.Float64, "worst_scenario": pl.String,
                "spread_charge": pl.Float64, "short_option_min": pl.Float64, "requirement": pl.Float64},
    )  # fmt: skip
    arr = pl.DataFrame(arrays, schema={"root": pl.String, "scenario": pl.String, "pnl": pl.Float64})
    return MarginEstimate(float(table["requirement"].sum()), table, arr)


def _is_option(product: object) -> bool:
    return hasattr(product, "strike")


def _spread_legs(pos: Sequence[Position], market: Market, root: str) -> float:
    """Quantity matched long against short across different contracts of the root (futures):
    min(total long, total short) over months that differ."""
    net: dict[str, float] = {}
    for p in pos:
        if _is_option(p.product):
            continue
        for u in p.product.underlyings:
            net[u] = net.get(u, 0.0) + p.quantity
    longs = sum(q for q in net.values() if q > 0)
    shorts = -sum(q for q in net.values() if q < 0)
    return min(longs, shorts)


def scan_range_from_history(
    returns: pl.DataFrame, horizon: int = 2, quantile: float = 0.99
) -> dict[str, float]:
    """A price scan range per column: the `quantile` of absolute `horizon`-day moves (simple
    returns from summed daily log returns, overlapping windows). Columns are daily log returns."""
    out = {}
    for col in returns.columns:
        if col == "date":
            continue
        x = returns[col].drop_nulls().to_numpy()
        if x.size < horizon + 20:
            raise ValueError(f"too few returns for {col}")
        moves = np.convolve(x, np.ones(horizon), mode="valid")
        out[col] = float(np.quantile(np.abs(np.expm1(moves)), quantile))
    return out
