"""American options on futures: Barone-Adesi-Whaley (fast, approximate) and a binomial tree.

References:
    Barone-Adesi & Whaley (1987), "Efficient Analytic Approximation of American Option
    Values", Journal of Finance 42(2): the quadratic approximation, eqs. (19)-(26) for the
    call and (25)-(29) for the put; options on futures are the cost-of-carry case b = 0.
    Cox, Ross & Rubinstein (1979), "Option Pricing: A Simplified Approach", Journal of
    Financial Economics 7(3): the binomial tree; on a futures price the up probability is
    (1 - d) / (u - d), as futures need no funding.

A futures option is exercised early only to earn interest on the intrinsic value, so with a
zero rate both engines give the European (Black-76) price.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from ..market import Market
from ..products import AmericanOption, EuropeanOption
from .base import Engine, black76, norm_cdf


def _inputs(p: AmericanOption, market: Market) -> tuple[float, float, float, float, float]:
    F = market.forward(p.underlying)
    T = market.t(p.expiry)
    sigma = market.vol(p.underlying, p.strike, p.expiry, F)
    return F, p.strike, sigma, T, market.zero_rate(T)


class BaroneAdesiWhaley(Engine):
    """Quadratic approximation for American options on futures (cost of carry b = 0)."""

    SUPPORTS = (AmericanOption,)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        F, K, sigma, T, r = _inputs(product, market)
        sign = 1.0 if product.kind == "call" else -1.0
        intrinsic = max(sign * (F - K), 0.0)
        if T <= 0 or sigma <= 0:
            return intrinsic
        df = market.discount(T)
        european = black76(F, K, sigma, T, df, product.kind)
        if r <= 0:
            return european  # no reason to exercise early
        sd = sigma * math.sqrt(T)
        M = 2 * r / (sigma * sigma)
        k = -math.expm1(-r * T)  # 1 - exp(-rT)
        # b = 0, so N = 2b / sigma^2 = 0 and q = (1 +- sqrt(1 + 4 M / k)) / 2.
        root = math.sqrt(1 + 4 * M / k)
        q = (1 + root) / 2 if sign > 0 else (1 - root) / 2

        def d1(S: float) -> float:
            return (math.log(S / K) + 0.5 * sd * sd) / sd

        def gap(S: float) -> float:
            # Value-matching at the critical price S*: exercise = European + early-exercise premium.
            premium = (1 - df * norm_cdf(sign * d1(S))) * S / q
            return sign * (S - K) - black76(S, K, sigma, T, df, product.kind) - sign * premium

        if sign > 0:
            lo, hi = K * (1 + 1e-9), K
            while gap(hi) <= 0 and hi < K * 1e6:
                lo, hi = hi, hi * 2
            hi = max(hi, K * (1 + 1e-6))
        else:
            hi, lo = K * (1 - 1e-9), K
            while gap(lo) <= 0 and lo > K * 1e-6:
                hi, lo = lo, lo / 2
        a, b = (lo, hi) if lo < hi else (hi, lo)
        if gap(a) * gap(b) > 0:  # no early-exercise boundary in range: the European value stands
            return max(european, intrinsic)
        S_star = brentq(gap, a, b, xtol=1e-12 * K)
        A = sign * (S_star / q) * (1 - df * norm_cdf(sign * d1(S_star)))
        if sign * (F - S_star) >= 0:
            return intrinsic  # beyond the boundary: exercise now
        return float(european + A * (F / S_star) ** q)


@dataclass(frozen=True)
class Binomial(Engine):
    """Cox-Ross-Rubinstein tree on the futures price; American or European exercise.

    The last step uses the Black-76 value instead of the payoff (the Black-Scholes smoothing of
    Broadie & Detemple 1996, "American Option Valuation", Review of Financial Studies 9(4)).
    A plain tree's price is piecewise linear in the forward, so bumped gammas come out near
    zero and deltas wobble; smoothing makes them usable and convergence close to monotone.
    2000 steps put a typical energy option within a fraction of a cent.
    """

    steps: int = 2000

    SUPPORTS = (AmericanOption, EuropeanOption)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        F = market.forward(product.underlying)
        K, T = product.strike, market.t(product.expiry)
        sigma = market.vol(product.underlying, K, product.expiry, F)
        sign = 1.0 if product.kind == "call" else -1.0
        intrinsic = max(sign * (F - K), 0.0)
        if T <= 0 or sigma <= 0:
            # No uncertainty left: an American holder exercises now, a European one waits.
            american_now = T <= 0 or isinstance(product, AmericanOption)
            return float(intrinsic if american_now else intrinsic * market.discount(T))
        n = max(self.steps, 2)
        dt = T / n
        u = math.exp(sigma * math.sqrt(dt))
        d = 1 / u
        p = (1 - d) / (u - d)
        disc = market.discount(T) ** (1 / n)  # one step of discounting
        american = isinstance(product, AmericanOption)
        j = np.arange(n)
        prices = F * u ** (n - 1 - 2 * j)  # nodes one step before expiry
        value = _black76_vector(prices, K, sigma, dt, disc, sign)
        if american:
            value = np.maximum(value, sign * (prices - K))
        for _ in range(n - 1):
            prices = prices[:-1] * d  # node prices one step earlier
            value = disc * (p * value[:-1] + (1 - p) * value[1:])
            if american:
                value = np.maximum(value, sign * (prices - K))
        return float(value[0])


def _black76_vector(F: np.ndarray, K: float, sigma: float, T: float, df: float, sign: float) -> np.ndarray:
    sd = sigma * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    return np.asarray(df * sign * (F * ndtr(sign * d1) - K * ndtr(sign * d2)))
