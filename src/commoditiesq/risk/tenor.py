"""Tenor-level risk and stress tests.

bucket_deltas splits a portfolio's forward delta by delivery period: each period of each
underlying's curve is bumped alone (and the flat forward, which products without a delivery
date read, is a bucket of its own), so the buckets add up to the parallel delta. stress
revalues the portfolio under named scenarios: parallel moves, curve twists and moves taken
from history, each a log return per underlying that may depend on time to delivery.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import numpy.typing as npt
import polars as pl

from ..pricing.market import Market
from .var import Position, _fx_moved, _with_contracts, portfolio_value

F64 = npt.NDArray[np.float64]
Shock = float | Callable[[F64], F64]  # log return, or log return as a function of years to delivery
FLAT = "forward"  # bucket label of the flat forward


def bucket_deltas(positions: Sequence[Position], market: Market, rel_bump: float = 1e-4) -> pl.DataFrame:
    """dV/dF per delivery period, by central differences, one bucket bumped at a time.

    Returns underlying, label, delivery_start, delivery_end (null for the flat forward),
    forward, delta (per unit of price) and dollar_delta (delta x forward, the PnL of a 100%
    move to first order). Underlyings come from the positions.
    """
    names = sorted({u for p in positions for u in p.product.underlyings})
    rows: list[dict[str, object]] = []
    for name in names:
        if name in market.forwards:
            F = float(market.forwards[name])
            h = rel_bump * (abs(F) or 1.0)
            up = replace(market, forwards={**market.forwards, name: F + h})
            down = replace(market, forwards={**market.forwards, name: F - h})
            delta = (portfolio_value(positions, up) - portfolio_value(positions, down)) / (2 * h)
            rows.append(_row(name, FLAT, None, None, F, delta))
        if name in market.curves:
            curve = market.curves[name]
            for k, label in enumerate(curve.labels):
                F = float(curve.price[k])
                h = rel_bump * (abs(F) or 1.0)
                values = []
                for sign in (1.0, -1.0):
                    price = curve.price.copy()
                    price[k] += sign * h
                    bumped = replace(market, curves={**market.curves, name: replace(curve, price=price)})
                    values.append(portfolio_value(positions, bumped))
                start, end = curve.delivery_start[k].astype(date), curve.delivery_end[k].astype(date)
                rows.append(_row(name, label, start, end, F, (values[0] - values[1]) / (2 * h)))
    schema = {
        "underlying": pl.String,
        "label": pl.String,
        "delivery_start": pl.Date,
        "delivery_end": pl.Date,
        "forward": pl.Float64,
        "delta": pl.Float64,
        "dollar_delta": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def _row(
    name: str, label: str, start: date | None, end: date | None, F: float, delta: float
) -> dict[str, object]:
    return {
        "underlying": name,
        "label": label,
        "delivery_start": start,
        "delivery_end": end,
        "forward": F,
        "delta": delta,
        "dollar_delta": delta * F,
    }


@dataclass(frozen=True)
class Scenario:
    """A named market move: a log return per underlying (a number, or a function of years to
    delivery applied to each curve period's midpoint; the flat forward takes its value at 0)
    and an absolute vol shift per underlying (flat vols and surfaces), and a log return of the
    dollar rate per currency (fx_shocks, {"GBP": -0.08})."""

    name: str
    shocks: Mapping[str, Shock]
    vol_shifts: Mapping[str, float] = field(default_factory=dict)
    fx_shocks: Mapping[str, float] = field(default_factory=dict)

    def apply(self, market: Market) -> Market:
        def at(shock: Shock, years: F64) -> F64:
            if callable(shock):
                return np.asarray(shock(years), dtype=np.float64)
            return np.full(years.shape, float(shock))

        unknown = set(self.shocks) - set(market.forwards) - set(market.curves)
        if unknown:
            raise KeyError(f"scenario {self.name!r} shocks {sorted(unknown)}, which the market does not have")
        forwards = dict(market.forwards)
        curves = dict(market.curves)
        for name, shock in self.shocks.items():
            if name in forwards:
                forwards[name] = float(forwards[name]) * math.exp(float(at(shock, np.zeros(1))[0]))
            if name in curves:
                c = curves[name]
                start = c.delivery_start.astype(np.float64)
                mid = start + (c.delivery_end.astype(np.float64) - start) / 2
                years = (mid - np.datetime64(market.asof, "D").astype(np.float64)) / 365.0
                moves = at(shock, np.maximum(years, 0.0))
                curves[name] = replace(c, price=c.price * np.exp(moves))
                # Contracts priced by code ("CLM24") move with their period of the curve,
                # unless the scenario names them itself.
                for label, move in zip(c.labels, moves, strict=True):
                    if label in forwards and label != name and label not in self.shocks:
                        forwards[label] = float(market.forwards[label]) * math.exp(float(move))
        shifts = _with_contracts(market, self.vol_shifts)
        vols = {n: v + shifts.get(n, 0.0) for n, v in market.vols.items()}
        surfaces = {n: s.shifted(shifts.get(n, 0.0)) for n, s in market.surfaces.items()}
        fx = _fx_moved(market, self.fx_shocks)
        return replace(market, forwards=forwards, curves=curves, vols=vols, surfaces=surfaces, fx=fx)


def parallel(
    name: str, moves: Mapping[str, float], vol_shifts: Mapping[str, float] | None = None
) -> Scenario:
    """Every tenor of each underlying moves by the same log return."""
    return Scenario(name, dict(moves), dict(vol_shifts or {}))


def twist(name: str, underlying: str, front: float, back: float, years: float = 1.0) -> Scenario:
    """Log return `front` at delivery now, `back` at `years` and beyond, linear in between
    (front > back steepens backwardation, the reverse flattens it)."""
    if years <= 0:
        raise ValueError("years must be > 0")

    def shock(t: F64) -> F64:
        return np.asarray(front + (back - front) * np.clip(t / years, 0.0, 1.0))

    return Scenario(name, {underlying: shock})


def from_history(name: str, levels: pl.DataFrame, start: date, end: date) -> Scenario:
    """The move between two dates of history: levels has a `date` column and one price column
    per underlying (a front-month or continuous series); each gets ln(level_end / level_start)."""
    if "date" not in levels.columns:
        raise ValueError("levels needs a date column")
    a, b = levels.filter(pl.col("date") == start), levels.filter(pl.col("date") == end)
    if a.is_empty() or b.is_empty():
        raise ValueError(f"levels has no row for {start if a.is_empty() else end}")
    moves = {}
    for col in levels.columns:
        if col == "date":
            continue
        x0, x1 = a[col][0], b[col][0]
        if x0 is None or x1 is None or x0 <= 0 or x1 <= 0:
            raise ValueError(f"{col}: a historical log move needs positive levels on both dates")
        moves[col] = math.log(x1 / x0)
    return Scenario(name, moves)


def stress(positions: Sequence[Position], market: Market, scenarios: Sequence[Scenario]) -> pl.DataFrame:
    """Full-revaluation PnL of each scenario: name, pnl. Sorted worst first."""
    base = portfolio_value(positions, market)
    pnl = [portfolio_value(positions, s.apply(market)) - base for s in scenarios]
    return pl.DataFrame({"scenario": [s.name for s in scenarios], "pnl": pnl}).sort("pnl")
