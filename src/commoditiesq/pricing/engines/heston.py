"""Heston stochastic volatility on a futures price.

    dF = F sqrt(v) dW1,   dv = kappa (theta - v) dt + xi sqrt(v) dW2,   d<W1, W2> = rho dt

(Heston 1993, "A closed-form solution for options with stochastic volatility", Review of
Financial Studies 6(2)), with no drift on F, as for any futures price under the risk-neutral
measure. European options are priced by Lewis's single-integral formula (Lewis 2001, "A Simple
Option Formula for General Jump-Diffusion and other Exponential Levy Processes"):

    C = df [F - sqrt(F K) / pi int_0^inf Re(e^{i u ln(F/K)} phi(u - i/2)) / (u^2 + 1/4) du]

with phi the characteristic function of ln(F_T / F_0) in the "little trap" form of Albrecher,
Mayer, Schoutens & Tistaert (2007), "The little Heston trap", Wilmott, which has no branch-cut
discontinuity at long maturities. Puts follow by parity. Heston.calibrate fits the five
parameters to implied vols.

Commodity smiles differ from equity: the vol-of-vol makes both wings rich, and rho is often
positive for products where rallies are violent (gas, power), negative for crude.
"""

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl
from scipy.integrate import quad
from scipy.optimize import least_squares

from ..market import Market
from ..products import EuropeanOption, Kind
from .base import Engine, black76


@dataclass(frozen=True)
class Heston(Engine):
    kappa: float  # mean reversion of variance, per year
    theta: float  # long-run variance
    xi: float  # vol of variance
    rho: float  # correlation of price and variance shocks
    v0: float  # variance today

    SUPPORTS = (EuropeanOption,)

    def __post_init__(self) -> None:
        if self.kappa <= 0 or self.theta <= 0 or self.xi <= 0 or self.v0 <= 0:
            raise ValueError("kappa, theta, xi and v0 must be positive")
        if not -1 < self.rho < 1:
            raise ValueError("rho must be in (-1, 1)")

    @property
    def feller(self) -> bool:
        """2 kappa theta >= xi^2: the variance never reaches zero."""
        return 2 * self.kappa * self.theta >= self.xi**2

    def cf(self, u: complex, T: float) -> complex:
        """E[exp(i u ln(F_T / F_0))]."""
        k, th, xi, rho, v0 = self.kappa, self.theta, self.xi, self.rho, self.v0
        iu = 1j * u
        b = k - rho * xi * iu
        d = cmath.sqrt(b * b + xi * xi * (iu + u * u))
        g = (b - d) / (b + d)
        e = cmath.exp(-d * T)
        C = k * th / xi**2 * ((b - d) * T - 2 * cmath.log((1 - g * e) / (1 - g)))
        D = (b - d) / xi**2 * (1 - e) / (1 - g * e)
        return cmath.exp(C + D * v0)

    def call(self, F: float, K: float, T: float, df: float = 1.0) -> float:
        if T <= 0:
            return df * max(F - K, 0.0)
        x = math.log(F / K)

        def integrand(u: float) -> float:
            return (cmath.exp(1j * u * x) * self.cf(u - 0.5j, T)).real / (u * u + 0.25)

        integral, _ = quad(integrand, 0.0, np.inf, limit=400, epsabs=1e-10, epsrel=1e-8)
        return float(df * (F - math.sqrt(F * K) / math.pi * integral))

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        F = market.forward(product.underlying)
        T = market.t(product.expiry)
        df = market.discount(T)
        call = self.call(F, product.strike, T, df)
        return call if product.kind == "call" else call - df * (F - product.strike)

    @classmethod
    def calibrate(
        cls, quotes: pl.DataFrame, asof: date, start: Sequence[float] = (2.0, 0.1, 0.5, -0.3, 0.1)
    ) -> "Heston":
        """Fit (kappa, theta, xi, rho, v0) to Black implied vols: quotes with expiry, strike,
        forward and vol (pricing.surfaces_from_settlements gives them). Least squares in vol."""
        need = {"expiry", "strike", "forward", "vol"}
        if not need <= set(quotes.columns):
            raise ValueError(f"quotes need columns {sorted(need)}")
        rows = list(quotes.select("expiry", "strike", "forward", "vol").iter_rows())
        if len(rows) < 5:
            raise ValueError("need at least five quotes for five parameters")

        def resid(p: np.ndarray) -> np.ndarray:
            model = cls(*(float(v) for v in p))
            out = []
            for expiry, K, F, vol in rows:
                T = (expiry - asof).days / 365.0
                try:
                    out.append(model.implied_vol(F, K, T) - vol)
                except ValueError:
                    out.append(1.0)
            return np.array(out)

        lo, hi = [1e-3, 1e-4, 1e-3, -0.99, 1e-4], [20.0, 4.0, 5.0, 0.99, 4.0]
        res = least_squares(resid, np.clip(start, lo, hi), bounds=(lo, hi), max_nfev=200)
        return cls(*(float(v) for v in res.x))

    def implied_vol(self, F: float, K: float, T: float) -> float:
        """The Black-76 vol of this model's (undiscounted) price at strike K, from the
        out-of-the-money side, by bisection."""
        kind: Kind = "call" if K >= F else "put"
        p = self.call(F, K, T)
        if kind == "put":
            p -= F - K
        lo, hi = 1e-4, 5.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if black76(F, K, mid, T, 1.0, kind) > p:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)
