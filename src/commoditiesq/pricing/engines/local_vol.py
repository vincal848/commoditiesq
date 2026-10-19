"""Dupire local volatility from an implied-vol surface, and a Monte Carlo engine on it.

The local vol that reproduces every European price of a surface (Dupire 1994, "Pricing with a
smile", Risk 7(1)) is, in total implied variance w(y, T) at log-moneyness y = ln(K / F_0)
(Gatheral 2006, The Volatility Surface, eq. 1.10; futures have no drift, so moneyness is
against today's futures price):

    sigma_loc^2(y, T) = dw/dT / [1 - y/w dw/dy + 1/4 (-1/4 - 1/w + y^2/w^2) (dw/dy)^2
                                 + 1/2 d^2w/dy^2]

Derivatives are central differences of the surface (VolSurface.w_at). LocalVolMC simulates
ln F with that vol on a grid (log-Euler) and prices European options (which it reproduces off
the surface, the check that it is right) and average-price options, where the smile's dynamics
matter and Turnbull-Wakeman's single vol does not see them.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ..market import Market
from ..products import AveragePriceOption, EuropeanOption
from ..vol import VolSurface
from .base import Engine

F64 = npt.NDArray[np.float64]


def local_vol(
    surface: VolSurface, y: npt.ArrayLike, T: float, dy: float = 1e-3, dT: float = 1e-3, strict: bool = True
) -> F64:
    """Dupire local vol at log-moneyness y (against today's futures price) and time T.

    strict: raise where the surface admits arbitrage (negative local variance), else hold the
    nearest valid value flat there (extrapolated SVI wings far from the quotes often do)."""
    yy = np.asarray(y, dtype=np.float64)
    T = max(T, 2 * dT)
    w = surface.w_at(yy, T)
    wT = (surface.w_at(yy, T + dT) - surface.w_at(yy, T - dT)) / (2 * dT)
    wp, wm = surface.w_at(yy + dy, T), surface.w_at(yy - dy, T)
    wy = (wp - wm) / (2 * dy)
    wyy = (wp - 2 * w + wm) / (dy * dy)
    denom = 1 - yy / w * wy + 0.25 * (-0.25 - 1 / w + yy * yy / (w * w)) * wy * wy + 0.5 * wyy
    var = np.where(denom > 1e-12, wT / np.maximum(denom, 1e-12), np.nan)
    bad = ~np.isfinite(var) | (var < 0)
    if strict and np.any(bad):
        raise ValueError("the surface admits arbitrage here (negative local variance)")
    if np.all(bad):
        raise ValueError(f"no arbitrage-free local vol at T={T:.3f}")
    if np.any(bad):
        ok = np.flatnonzero(~bad)
        nearest = ok[np.abs(np.arange(yy.size)[:, None] - ok[None, :]).argmin(axis=1)]
        var = var[nearest]
    return np.asarray(np.sqrt(var), dtype=np.float64)


@dataclass(frozen=True)
class LocalVolMC(Engine):
    """Monte Carlo on Dupire local vol from Market.surfaces[underlying]."""

    n_paths: int = 50_000
    steps_per_year: int = 200
    seed: int = 0
    y_grid: tuple[float, float, int] = (-1.0, 1.0, 161)  # tabulated here, flat beyond

    SUPPORTS = (EuropeanOption, AveragePriceOption)

    def _paths(self, surface: VolSurface, T: float, times: F64) -> F64:
        """ln(F_t / F_0) at `times` (sorted, within (0, T]): (paths, len(times))."""
        n = max(math.ceil(T * self.steps_per_year), 4)
        dt = T / n
        grid_y = np.linspace(*self.y_grid[:2], self.y_grid[2])
        rng = np.random.default_rng(self.seed)
        x = np.zeros(self.n_paths)
        out = np.empty((self.n_paths, times.size))
        j = 0
        for step in range(n):
            t = step * dt
            sig_row = local_vol(surface, grid_y, t + 0.5 * dt, strict=False)
            sig = np.interp(x, grid_y, sig_row)
            x = x - 0.5 * sig * sig * dt + sig * math.sqrt(dt) * rng.standard_normal(self.n_paths)
            t_next = (step + 1) * dt
            while j < times.size and times[j] <= t_next + 1e-12:
                out[:, j] = x
                j += 1
        while j < times.size:
            out[:, j] = x
            j += 1
        return out

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        name = product.underlying
        if name not in market.surfaces:
            raise KeyError(f"LocalVolMC needs a vol surface for {name!r}")
        surface = market.surfaces[name]
        F0 = market.forward(name)
        if isinstance(product, EuropeanOption):
            T = market.t(product.expiry)
            if T <= 0:
                return float(_payoff(np.array([F0]), product.strike, product.kind)[0])
            x = self._paths(surface, T, np.array([T]))[:, 0]
            return float(market.discount(T) * _payoff(F0 * np.exp(x), product.strike, product.kind).mean())
        future = product.check(market.asof)
        n = len(product.fixings)
        known = sum(product.past_fixings)
        T = market.t(product.pays_on)
        if not future:
            return float(market.discount(T) * _payoff(np.array([known / n]), product.strike, product.kind)[0])
        times = np.array([max(market.t(d), 1e-8) for d in future])
        x = self._paths(surface, float(times[-1]), times)
        avg = (known + (F0 * np.exp(x)).sum(axis=1)) / n
        return float(market.discount(T) * _payoff(avg, product.strike, product.kind).mean())


def _payoff(x: F64, strike: float, kind: str) -> F64:
    return np.asarray(np.maximum(x - strike, 0.0) if kind == "call" else np.maximum(strike - x, 0.0))
