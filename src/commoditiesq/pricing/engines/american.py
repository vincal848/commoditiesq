"""American options on futures: Barone-Adesi-Whaley (fast, approximate) and a binomial tree.

References:
    Barone-Adesi & Whaley (1987), "Efficient Analytic Approximation of American Option
    Values", Journal of Finance 42(2): the quadratic approximation, eqs. (19)-(26) for the
    call and (25)-(29) for the put; options on futures are the cost-of-carry case b = 0.
    Cox, Ross & Rubinstein (1979), "Option Pricing: A Simplified Approach", Journal of
    Financial Economics 7(3): the binomial tree; on a futures price the up probability is
    (1 - d) / (u - d), as futures need no funding.

    Bjerksund & Stensland (2002), "Closed Form Valuation of American Options", NHH discussion
    paper (the two-step flat boundary); the formulas as in Haug, "The Complete Guide to Option
    Pricing Formulas" (2nd ed., 2007), section 3.10.2. A put on a futures price is a call with
    spot and strike swapped (the American put-call transformation with cost of carry 0).

A futures option is exercised early only to earn interest on the intrinsic value, so with a
zero rate every engine gives the European (Black-76) price.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, owens_t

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


def bivariate_normal_cdf(h: float, k: float, rho: float) -> float:
    """P(X <= h, Y <= k) for standard normals with correlation rho, exactly, through Owen's T
    function (Owen 1956, "Tables for computing bivariate normal probabilities", Ann. Math. Stat. 27)."""
    if rho >= 1.0:
        return float(ndtr(min(h, k)))
    if rho <= -1.0:
        return float(max(ndtr(h) - ndtr(-k), 0.0))
    h = h if abs(h) > 1e-12 else math.copysign(1e-12, h)
    k = k if abs(k) > 1e-12 else math.copysign(1e-12, k)
    s = math.sqrt(1.0 - rho * rho)
    c = 0.0 if h * k > 0 else 0.5
    return float(
        0.5 * ndtr(h)
        + 0.5 * ndtr(k)
        - owens_t(h, (k - rho * h) / (h * s))
        - owens_t(k, (h - rho * k) / (k * s))
        - c
    )


def _bs2002_call(S: float, X: float, T: float, r: float, b: float, v: float) -> float:
    """Bjerksund-Stensland (2002) American call with cost of carry b (Haug 2007, 3.10.2)."""
    if b >= r:  # never exercised early: the European value
        sd = v * math.sqrt(T)
        d1 = (math.log(S / X) + (b + 0.5 * v * v) * T) / sd
        return S * math.exp((b - r) * T) * float(ndtr(d1)) - X * math.exp(-r * T) * float(ndtr(d1 - sd))
    v2 = v * v
    beta = (0.5 - b / v2) + math.sqrt((b / v2 - 0.5) ** 2 + 2 * r / v2)
    b_inf = beta / (beta - 1) * X
    b0 = max(X, r / (r - b) * X)
    t1 = 0.5 * (math.sqrt(5) - 1) * T
    h1 = -(b * t1 + 2 * v * math.sqrt(t1)) * X * X / ((b_inf - b0) * b0)
    h2 = -(b * T + 2 * v * math.sqrt(T)) * X * X / ((b_inf - b0) * b0)
    i1 = b0 + (b_inf - b0) * (1 - math.exp(h1))
    i2 = b0 + (b_inf - b0) * (1 - math.exp(h2))
    if i2 <= S:
        return S - X
    a1 = (i1 - X) * i1 ** (-beta)
    a2 = (i2 - X) * i2 ** (-beta)

    def phi(t: float, g: float, H: float, bound: float) -> float:
        lam = (-r + g * b + 0.5 * g * (g - 1) * v2) * t
        d = -(math.log(S / H) + (b + (g - 0.5) * v2) * t) / (v * math.sqrt(t))
        kappa = 2 * b / v2 + 2 * g - 1
        reflected = float(ndtr(d - 2 * math.log(bound / S) / (v * math.sqrt(t))))
        return float(math.exp(lam) * S**g * (float(ndtr(d)) - (bound / S) ** kappa * reflected))

    def psi(t2: float, g: float, H: float, I2: float, I1: float, t1_: float) -> float:
        drift = b + (g - 0.5) * v2
        s1, s2 = v * math.sqrt(t1_), v * math.sqrt(t2)
        e1 = (math.log(S / I1) + drift * t1_) / s1
        e2 = (math.log(I2 * I2 / (S * I1)) + drift * t1_) / s1
        e3 = (math.log(S / I1) - drift * t1_) / s1
        e4 = (math.log(I2 * I2 / (S * I1)) - drift * t1_) / s1
        f1 = (math.log(S / H) + drift * t2) / s2
        f2 = (math.log(I2 * I2 / (S * H)) + drift * t2) / s2
        f3 = (math.log(I1 * I1 / (S * H)) + drift * t2) / s2
        f4 = (math.log(S * I1 * I1 / (H * I2 * I2)) + drift * t2) / s2
        rho = math.sqrt(t1_ / t2)
        lam = -r + g * b + 0.5 * g * (g - 1) * v2
        kappa = 2 * b / v2 + 2 * g - 1
        terms = (
            bivariate_normal_cdf(-e1, -f1, rho)
            - (I2 / S) ** kappa * bivariate_normal_cdf(-e2, -f2, rho)
            - (I1 / S) ** kappa * bivariate_normal_cdf(-e3, -f3, -rho)
            + (I1 / I2) ** kappa * bivariate_normal_cdf(-e4, -f4, -rho)
        )
        return float(math.exp(lam * t2) * S**g * terms)

    return float(
        a2 * S**beta
        - a2 * phi(t1, beta, i2, i2)
        + phi(t1, 1, i2, i2)
        - phi(t1, 1, i1, i2)
        - X * phi(t1, 0, i2, i2)
        + X * phi(t1, 0, i1, i2)
        + a1 * phi(t1, beta, i1, i2)
        - a1 * psi(T, beta, i1, i2, i1, t1)
        + psi(T, 1, i1, i2, i1, t1)
        - psi(T, 1, X, i2, i1, t1)
        - X * psi(T, 0, i1, i2, i1, t1)
        + X * psi(T, 0, X, i2, i1, t1)
    )


class BjerksundStensland(Engine):
    """Bjerksund-Stensland (2002) closed form for American options on futures: more accurate
    than Barone-Adesi-Whaley at longer maturities, and still analytic (no tree)."""

    SUPPORTS = (AmericanOption,)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        F, K, sigma, T, r = _inputs(product, market)
        sign = 1.0 if product.kind == "call" else -1.0
        intrinsic = max(sign * (F - K), 0.0)
        if T <= 0 or sigma <= 0:
            return intrinsic
        if r <= 0:
            return black76(F, K, sigma, T, market.discount(T), product.kind)
        # Futures: cost of carry 0. A put is the call with spot and strike swapped (carry r - b = r, -b = 0).
        value = _bs2002_call(F, K, T, r, 0.0, sigma) if sign > 0 else _bs2002_call(K, F, T, r, 0.0, sigma)
        return float(max(value, intrinsic))
