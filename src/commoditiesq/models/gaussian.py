"""Gaussian commodity price models, each defined by its exact conditional moments.

References:
- Schwartz (1997), "The Stochastic Behavior of Commodity Prices", J. Finance 52(3), model 1.
- Schwartz & Smith (2000), "Short-Term Variations and Long-Term Dynamics in Commodity
  Prices", Management Science 46(7).
- Lucia & Schwartz (2002), "Electricity Prices and Power Derivatives", Review of
  Derivatives Research 5(1): the two-factor model with a deterministic seasonal term.
"""

import math
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt

from .base import F64, GaussianModel, Measure, Moments
from .fitting import Transform
from .panel import FuturesPanel


def _arr(tau: npt.ArrayLike) -> F64:
    return np.asarray(tau, dtype=np.float64)


def _scalar_factor(M: F64, m: F64, V: F64) -> Moments:
    return M[..., None, None], m[..., None], V[..., None, None]


@dataclass(frozen=True)
class GBM(GaussianModel):
    """Geometric Brownian motion: the random-walk benchmark. Factor: ln S.

    mu: real-world drift of S. mu_q: risk-neutral drift (cost of carry), so F(0, T) = S0 exp(mu_q T).
    """

    mu: float
    sigma: float
    mu_q: float

    n_factors: ClassVar[int] = 1
    TRANSFORMS: ClassVar[dict[str, Transform]] = {"mu": "real", "sigma": "pos", "mu_q": "real"}

    def __post_init__(self) -> None:
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")

    def moments(self, tau: npt.ArrayLike, measure: Measure) -> Moments:
        t = _arr(tau)
        drift = self.mu if measure == "P" else self.mu_q
        return _scalar_factor(np.ones_like(t), (drift - 0.5 * self.sigma**2) * t, self.sigma**2 * t)

    @classmethod
    def start(cls, panel: FuturesPanel) -> Self:
        return cls(mu=0.0, sigma=0.3, mu_q=0.0)


@dataclass(frozen=True)
class Schwartz1F(GaussianModel):
    """Schwartz (1997) one-factor: d ln S = kappa (alpha - ln S) dt + sigma dW. Factor: ln S.

    Under Q the mean level is alpha - lam / kappa (lam: market price of risk times sigma).
    """

    kappa: float
    alpha: float
    sigma: float
    lam: float = 0.0

    n_factors: ClassVar[int] = 1
    TRANSFORMS: ClassVar[dict[str, Transform]] = {
        "kappa": "pos",
        "alpha": "real",
        "sigma": "pos",
        "lam": "real",
    }

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise ValueError("kappa must be > 0")
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")

    def moments(self, tau: npt.ArrayLike, measure: Measure) -> Moments:
        t = _arr(tau)
        k = self.kappa
        level = self.alpha if measure == "P" else self.alpha - self.lam / k
        one_minus_e = -np.expm1(-k * t)
        var = self.sigma**2 * -np.expm1(-2 * k * t) / (2 * k)
        return _scalar_factor(1.0 - one_minus_e, level * one_minus_e, var)

    @classmethod
    def start(cls, panel: FuturesPanel) -> Self:
        return cls(kappa=1.0, alpha=float(np.nanmean(panel.log_price)), sigma=0.3, lam=0.0)


@dataclass(frozen=True)
class SchwartzSmith(GaussianModel):
    """Schwartz & Smith (2000): ln S = chi + xi.

    chi: short-term deviation, d chi = -kappa chi dt + sigma_chi dW_chi
    xi:  long-term level,       d xi  = mu_xi dt + sigma_xi dW_xi,  corr(dW_chi, dW_xi) = rho
    Under Q the drifts shift by the risk premia: chi by -lam_chi, xi by -lam_xi.
    """

    kappa: float
    sigma_chi: float
    sigma_xi: float
    rho: float
    mu_xi: float
    lam_chi: float = 0.0
    lam_xi: float = 0.0

    n_factors: ClassVar[int] = 2
    TRANSFORMS: ClassVar[dict[str, Transform]] = {
        "kappa": "pos",
        "sigma_chi": "pos",
        "sigma_xi": "pos",
        "rho": "corr",
        "mu_xi": "real",
        "lam_chi": "real",
        "lam_xi": "real",
    }

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise ValueError("kappa must be > 0")
        if self.sigma_chi < 0 or self.sigma_xi < 0:
            raise ValueError("volatilities must be >= 0")
        if not -1 <= self.rho <= 1:
            raise ValueError("rho must be in [-1, 1]")

    def moments(self, tau: npt.ArrayLike, measure: Measure) -> Moments:
        t = _arr(tau)
        k, sc, sx = self.kappa, self.sigma_chi, self.sigma_xi
        one_minus_e = -np.expm1(-k * t)
        M = np.zeros((*t.shape, 2, 2))
        M[..., 0, 0] = 1.0 - one_minus_e
        M[..., 1, 1] = 1.0
        m = np.zeros((*t.shape, 2))
        if measure == "Q":
            m[..., 0] = -(self.lam_chi / k) * one_minus_e
            m[..., 1] = (self.mu_xi - self.lam_xi) * t
        else:
            m[..., 1] = self.mu_xi * t
        V = np.empty((*t.shape, 2, 2))
        V[..., 0, 0] = sc**2 * -np.expm1(-2 * k * t) / (2 * k)
        V[..., 0, 1] = V[..., 1, 0] = self.rho * sc * sx * one_minus_e / k
        V[..., 1, 1] = sx**2 * t
        return M, m, V

    @classmethod
    def start(cls, panel: FuturesPanel) -> Self:
        return cls(kappa=1.0, sigma_chi=0.3, sigma_xi=0.2, rho=0.0, mu_xi=0.0)


@dataclass(frozen=True)
class LuciaSchwartz(SchwartzSmith):
    """Schwartz-Smith factors plus a deterministic annual cycle (Lucia & Schwartz 2002):

        ln S_t = a1 cos(2 pi phase) + b1 sin(2 pi phase) + chi_t + xi_t

    where phase is the calendar fraction of the year; phase0 is the phase at t = 0.
    The cycle peaks at phase atan2(b1, a1) / (2 pi).
    """

    a1: float = 0.0
    b1: float = 0.0
    phase0: float = 0.0  # a field here; a read-only property (always 0) on the base

    TRANSFORMS: ClassVar[dict[str, Transform]] = {**SchwartzSmith.TRANSFORMS, "a1": "real", "b1": "real"}

    def season(self, phase: F64) -> F64:
        angle = 2 * math.pi * np.asarray(phase, dtype=np.float64)
        return np.asarray(self.a1 * np.cos(angle) + self.b1 * np.sin(angle))

    @classmethod
    def start(cls, panel: FuturesPanel) -> Self:
        return cls(kappa=1.0, sigma_chi=0.3, sigma_xi=0.2, rho=0.0, mu_xi=0.0)


@dataclass(frozen=True)
class GibsonSchwartz(GaussianModel):
    """Gibson & Schwartz (1990), Schwartz (1997) model 2: spot and stochastic convenience yield.

        dS / S = (mu - delta) dt + sigma_s dW_s
        d delta = kappa (alpha - delta) dt + sigma_d dW_d,   corr = rho

    Factors: (ln S, delta). Under Q the spot drifts at r - delta and the
    yield reverts to alpha - lam / kappa. r is a fixed input (it is not
    identified separately from alpha in a futures fit; fix it with fixed={"r": ...}).
    Equivalent to Schwartz-Smith (Schwartz & Smith 2000).
    """

    mu: float
    kappa: float
    alpha: float
    sigma_s: float
    sigma_d: float
    rho: float
    lam: float = 0.0
    r: float = 0.0

    n_factors: ClassVar[int] = 2
    TRANSFORMS: ClassVar[dict[str, Transform]] = {
        "mu": "real",
        "kappa": "pos",
        "alpha": "real",
        "sigma_s": "pos",
        "sigma_d": "pos",
        "rho": "corr",
        "lam": "real",
    }

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise ValueError("kappa must be > 0")
        if self.sigma_s < 0 or self.sigma_d < 0:
            raise ValueError("volatilities must be >= 0")
        if not -1 <= self.rho <= 1:
            raise ValueError("rho must be in [-1, 1]")

    def loading(self) -> F64:
        return np.array([1.0, 0.0])

    def moments(self, tau: npt.ArrayLike, measure: Measure) -> Moments:
        t = _arr(tau)
        k, s1, s2, r = self.kappa, self.sigma_s, self.sigma_d, self.rho
        drift = self.mu if measure == "P" else self.r
        level = self.alpha if measure == "P" else self.alpha - self.lam / k
        one_minus_e = -np.expm1(-k * t)
        one_minus_e2 = -np.expm1(-2 * k * t)
        M = np.zeros((*t.shape, 2, 2))
        M[..., 0, 0] = 1.0
        M[..., 0, 1] = -one_minus_e / k
        M[..., 1, 1] = 1.0 - one_minus_e
        m = np.empty((*t.shape, 2))
        m[..., 0] = (drift - 0.5 * s1**2 - level) * t + level * one_minus_e / k
        m[..., 1] = level * one_minus_e
        V = np.empty((*t.shape, 2, 2))
        V[..., 0, 0] = (
            s1**2 * t
            + s2**2 / k**2 * (t - 2 * one_minus_e / k + one_minus_e2 / (2 * k))
            - 2 * r * s1 * s2 / k * (t - one_minus_e / k)
        )
        V[..., 1, 1] = s2**2 * one_minus_e2 / (2 * k)
        V[..., 0, 1] = V[..., 1, 0] = r * s1 * s2 * one_minus_e / k - s2**2 / k * (
            one_minus_e / k - one_minus_e2 / (2 * k)
        )
        return M, m, V

    @classmethod
    def start(cls, panel: FuturesPanel) -> Self:
        return cls(mu=0.0, kappa=1.0, alpha=0.0, sigma_s=0.3, sigma_d=0.3, rho=0.5)
