"""Value at risk by full revaluation (historical, Monte Carlo) and by delta-normal approximation.

Risk factors are the log returns of each underlying's forward price; a shock
moves the scalar forward and every period of the underlying's curve by the
same log return. PnL is portfolio value after the shock minus before. VaR and
ES are reported as positive losses at confidence alpha.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.stats import norm

from ..curves import ForwardCurve
from ..pricing.engines import Engine
from ..pricing.market import Market

F64 = npt.NDArray[np.float64]
LOG_BUMP = 1e-4


@dataclass(frozen=True)
class Position:
    """`quantity` of `product`, valued by `engine` in `currency` (the currency the product is
    priced in: GBP for NBP, EUR for TTF) and converted to US dollars with Market.fx."""

    product: Any
    engine: Engine
    quantity: float = 1.0
    currency: str = "USD"


@dataclass(frozen=True, eq=False)
class RiskResult:
    var: float
    es: float
    pnl: F64  # the PnL distribution behind the numbers


def root_of(name: str, market: Market) -> str:
    """The root an underlying belongs to: itself if it has a curve, else the curve listing it
    as a contract ("CLM24" -> "CL"), else the name itself."""
    if name in market.curves:
        return name
    return next((r for r, c in market.curves.items() if name in c.labels), name)


def portfolio_value(positions: Sequence[Position], market: Market) -> float:
    """Value of the book in US dollars (each position converted at market.fx_rate)."""
    return sum(p.quantity * p.engine.price(p.product, market) * market.fx_rate(p.currency) for p in positions)


def _with_contracts(market: Market, by_name: Mapping[str, float]) -> dict[str, float]:
    """Extend per-root values to the root's contracts (its curve labels) not named themselves."""
    out = dict(by_name)
    for name, value in by_name.items():
        if name in market.curves:
            for label in market.curves[name].labels:
                out.setdefault(label, value)
    return out


def shocked(
    market: Market,
    log_returns: Mapping[str, float],
    vol_shifts: Mapping[str, float] | None = None,
    fx_returns: Mapping[str, float] | None = None,
) -> Market:
    """The market after each named forward (and its curve) moves by the given log return, and
    each named currency's dollar rate by its own (fx_returns, {"EUR": -0.05}).

    A root's move also moves its contracts priced by code (the curve's labels, "CLM24"), unless
    they have a move of their own; the same holds for vol shifts.
    """
    log_returns = _with_contracts(market, log_returns)
    forwards = {n: f * math.exp(log_returns.get(n, 0.0)) for n, f in market.forwards.items()}
    curves = {
        n: ForwardCurve(
            c.asof,
            c.labels,
            c.delivery_start,
            c.delivery_end,
            c.price * math.exp(log_returns.get(n, 0.0)),
            c.unit,
        )
        for n, c in market.curves.items()
    }
    shifts = _with_contracts(market, vol_shifts or {})
    vols = {n: v + shifts.get(n, 0.0) for n, v in market.vols.items()}
    surfaces = {n: s.shifted(shifts.get(n, 0.0)) for n, s in market.surfaces.items()}
    fx = _fx_moved(market, fx_returns or {})
    return replace(market, forwards=forwards, curves=curves, vols=vols, surfaces=surfaces, fx=fx)


def _fx_moved(market: Market, log_returns: Mapping[str, float]) -> dict[str, float]:
    unknown = set(log_returns) - set(market.fx)
    if unknown:
        raise KeyError(f"no fx rate for {sorted(unknown)}")
    return {c: float(r) * math.exp(log_returns.get(c, 0.0)) for c, r in market.fx.items()}


def scenario_pnl(
    positions: Sequence[Position], market: Market, scenarios: Sequence[Mapping[str, float]]
) -> F64:
    """Full-revaluation PnL for each scenario (a mapping of underlying -> log return)."""
    base = portfolio_value(positions, market)
    return np.array([portfolio_value(positions, shocked(market, s)) - base for s in scenarios])


def _require_factors(positions: Sequence[Position], names: Sequence[str], market: Market) -> None:
    """Every underlying a position depends on must be a risk factor, or a contract of a root that
    is one (a "CL" move covers "CLM24"): a missing one would get a zero shock in every scenario
    and drop out of the VaR without a word."""
    covered = set(_with_contracts(market, dict.fromkeys(names, 0.0)))
    needed = {u for p in positions for u in p.product.underlyings}
    missing = sorted(needed - covered)
    if missing:
        raise ValueError(f"no risk factor for {missing}: the positions depend on them; add them")


def _var_es(pnl: F64, alpha: float) -> RiskResult:
    var = -float(np.quantile(pnl, 1 - alpha))
    return RiskResult(var, -float(pnl[pnl <= -var].mean()), pnl)


def historical_var(
    positions: Sequence[Position], market: Market, returns: pl.DataFrame, alpha: float = 0.99
) -> RiskResult:
    """Revalue the portfolio under each historical day's log returns (columns named by underlying)."""
    names = returns.columns
    _require_factors(positions, names, market)
    if returns.null_count().sum_horizontal()[0] > 0:
        raise ValueError("returns have missing values; a null would be a zero shock (drop or fill them)")
    scenarios = [dict(zip(names, row, strict=True)) for row in returns.iter_rows()]
    return _var_es(scenario_pnl(positions, market, scenarios), alpha)


def monte_carlo_var(
    positions: Sequence[Position],
    market: Market,
    names: Sequence[str],
    cov: npt.ArrayLike,
    alpha: float = 0.99,
    n_paths: int = 100_000,
    seed: int | None = 0,
) -> RiskResult:
    """Full revaluation under jointly normal log returns with covariance `cov` (one horizon)."""
    _require_factors(positions, names, market)
    C = np.asarray(cov, dtype=np.float64)
    if C.shape != (len(names), len(names)):
        raise ValueError(f"cov must be {len(names)}x{len(names)} to match names, got {C.shape}")
    w, U = np.linalg.eigh(C)
    L = U * np.sqrt(np.clip(w, 0.0, None))
    draws = np.random.default_rng(seed).standard_normal((n_paths, len(names))) @ L.T
    return _var_es(scenario_pnl(positions, market, [dict(zip(names, d, strict=True)) for d in draws]), alpha)


def dollar_deltas(positions: Sequence[Position], market: Market, names: Sequence[str]) -> F64:
    """dV / d ln F for each underlying, by central difference."""
    out = []
    for n in names:
        up = portfolio_value(positions, shocked(market, {n: LOG_BUMP}))
        down = portfolio_value(positions, shocked(market, {n: -LOG_BUMP}))
        out.append((up - down) / (2 * LOG_BUMP))
    return np.array(out)


def delta_normal_var(
    positions: Sequence[Position],
    market: Market,
    names: Sequence[str],
    cov: npt.ArrayLike,
    alpha: float = 0.99,
) -> float:
    """First-order VaR: z_alpha sqrt(delta' cov delta). Blind to gamma."""
    _require_factors(positions, names, market)
    d = dollar_deltas(positions, market, names)
    return float(norm.ppf(alpha) * math.sqrt(d @ np.asarray(cov, dtype=np.float64) @ d))


def factor_exposures(
    positions: Sequence[Position], market: Market, names: Sequence[str], loadings: npt.ArrayLike
) -> F64:
    """PnL per unit of each curve factor: if d ln F = loadings @ f, then dV ~= exposures @ f."""
    _require_factors(positions, names, market)
    return np.asarray(np.asarray(loadings, dtype=np.float64).T @ dollar_deltas(positions, market, names))
