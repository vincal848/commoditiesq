"""Implied volatility surfaces: one SVI smile per option expiry, interpolated in total variance.

References:
    Gatheral (2004), "A parsimonious arbitrage-free implied volatility parameterization", Global
    Derivatives & Risk Management, Madrid.
    Gatheral & Jacquier (2014), "Arbitrage-free SVI volatility surfaces", Quantitative Finance
    14(1): raw SVI, eq. (3.1); the butterfly condition g(k) >= 0, eq. (2.1); calendar spread
    arbitrage as total variance decreasing in maturity, Lemma 2.1; Vogt's arbitrageable slice,
    Example 3.1.

Moneyness is log-moneyness k = ln(K / F). Total implied variance is w = sigma_imp^2 T.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from itertools import pairwise

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.optimize import least_squares

F64 = npt.NDArray[np.float64]
DAYS_PER_YEAR = 365.0  # the same ACT/365 as Market.t
K_GRID = np.linspace(-1.5, 1.5, 601)  # log-moneyness range for the arbitrage checks


@dataclass(frozen=True)
class SVI:
    """Raw SVI total implied variance for one expiry (Gatheral & Jacquier 2014, eq. 3.1):

        w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))

    b >= 0, |rho| < 1, sigma > 0 and a + b sigma sqrt(1 - rho^2) >= 0, so w is non-negative.
    """

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self) -> None:
        if self.b < 0 or not -1 < self.rho < 1 or self.sigma <= 0:
            raise ValueError("SVI needs b >= 0, |rho| < 1 and sigma > 0")
        if self.a + self.b * self.sigma * math.sqrt(1 - self.rho**2) < -1e-12:
            raise ValueError("SVI parameters give negative total variance")

    def w(self, k: npt.ArrayLike) -> F64:
        x = np.asarray(k, dtype=np.float64) - self.m
        return np.asarray(self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2)))

    def _derivatives(self, k: npt.ArrayLike) -> tuple[F64, F64, F64]:
        x = np.asarray(k, dtype=np.float64) - self.m
        s = np.sqrt(x * x + self.sigma**2)
        w = self.a + self.b * (self.rho * x + s)
        return w, self.b * (self.rho + x / s), self.b * self.sigma**2 / s**3

    def g(self, k: npt.ArrayLike) -> F64:
        """Durrleman's function (Gatheral & Jacquier 2014, eq. 2.1); the slice is free of butterfly
        arbitrage when g(k) >= 0 for all k (and w > 0):

            g = (1 - k w' / (2 w))^2 - w'^2 / 4 (1 / w + 1 / 4) + w'' / 2
        """
        kk = np.asarray(k, dtype=np.float64)
        w, w1, w2 = self._derivatives(kk)
        return np.asarray((1 - kk * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2)

    def butterfly_arbitrage(self, k: npt.ArrayLike = K_GRID) -> bool:
        """True if g < 0 (or w <= 0) somewhere on the grid: the implied density would be negative."""
        kk = np.asarray(k, dtype=np.float64)
        return bool(np.any(self.w(kk) <= 0) or np.any(self.g(kk) < -1e-10))

    @classmethod
    def fit(cls, k: npt.ArrayLike, w: npt.ArrayLike, weights: npt.ArrayLike | None = None) -> "SVI":
        """Least-squares fit of total variance: for each of five starting m, the quasi-explicit
        two-parameter search, then a short bounded polish of all five parameters.

        Needs at least five quotes (five parameters). The non-negative variance constraint
        enters as a penalty; a fit that still violates it raises.
        """
        kk, ww = np.asarray(k, dtype=np.float64), np.asarray(w, dtype=np.float64)
        if kk.shape != ww.shape or kk.size < 5:
            raise ValueError("SVI.fit needs k and w of equal length, at least 5 quotes")
        if np.any(ww <= 0):
            raise ValueError("total variances must be positive")
        sw = np.ones_like(kk) if weights is None else np.sqrt(np.asarray(weights, dtype=np.float64))
        scale = float(ww.mean())

        def residuals(p: F64) -> F64:
            a, b, rho, m, sigma = p
            x = kk - m
            model = a + b * (rho * x + np.sqrt(x * x + sigma**2))
            floor = min(a + b * sigma * math.sqrt(max(1 - rho * rho, 0.0)), 0.0)
            return np.append(sw * (model - ww) / scale, 1e3 * floor / scale)

        lo = [-np.inf, 0.0, -0.999, kk.min() - 1.0, 1e-4]
        hi = [np.inf, np.inf, 0.999, kk.max() + 1.0, 5.0]

        def linear(m: float, sigma: float) -> F64:
            """Quasi-explicit step (Zeliade 2009): for fixed m and sigma, w = a + c x + d sqrt(x^2 +
            sigma^2) is linear in (a, c, d) with c = b rho, d = b; solve it, then project onto
            b >= 0, |rho| <= 0.999."""
            x = kk - m
            A = np.column_stack([np.ones_like(x), x, np.sqrt(x * x + sigma * sigma)]) * sw[:, None]
            a_, c_, d_ = np.linalg.lstsq(A, sw * ww, rcond=None)[0]
            d_ = max(float(d_), 0.0)
            c_ = float(np.clip(c_, -0.999 * d_, 0.999 * d_))
            rest = ww - c_ * x - d_ * np.sqrt(x * x + sigma * sigma)
            a_ = float(np.sum(sw * sw * rest) / np.sum(sw * sw))
            rho_ = c_ / d_ if d_ > 0 else 0.0
            return np.array([a_, d_, rho_, m, sigma])

        def outer(q: F64) -> F64:
            return residuals(linear(float(q[0]), float(math.exp(q[1]))))

        best = None
        for m0 in np.linspace(kk.min(), kk.max(), 5):
            box = ([lo[3], math.log(lo[4])], [hi[3], math.log(hi[4])])
            q = least_squares(outer, [float(m0), math.log(0.1)], bounds=box, max_nfev=200)
            start = np.clip(
                linear(float(q.x[0]), float(math.exp(q.x[1]))), np.array(lo) + 1e-12, np.array(hi) - 1e-12
            )
            res = least_squares(residuals, start, bounds=(lo, hi), x_scale="jac", max_nfev=300)
            if best is None or res.cost < best.cost:
                best = res
        assert best is not None
        a, b, rho, m, sigma = (float(v) for v in best.x)
        return cls(a, b, rho, m, sigma)


@dataclass(frozen=True, eq=False)
class VolSurface:
    """Implied vols by strike and expiry for one underlying: an SVI slice per option expiry.

    Between slices, total variance is interpolated linearly in time at constant log-moneyness;
    before the first slice and after the last, the nearest slice's implied vol is held. This
    keeps the surface free of calendar arbitrage whenever the slices are (Gatheral & Jacquier
    2014, Lemma 2.1). `shift` is a parallel shift of implied vol, used for vega bumps.
    """

    asof: date
    expiries: tuple[date, ...]
    slices: tuple[SVI, ...]
    shift: float = 0.0

    def __post_init__(self) -> None:
        if not self.expiries or len(self.expiries) != len(self.slices):
            raise ValueError("a surface needs one slice per expiry, at least one")
        if any(b <= a for a, b in zip(self.expiries, self.expiries[1:], strict=False)):
            raise ValueError("expiries must be strictly increasing")
        if self.expiries[0] <= self.asof:
            raise ValueError("every slice must expire after the surface's asof")

    @property
    def times(self) -> F64:
        return np.array([(e - self.asof).days / DAYS_PER_YEAR for e in self.expiries])

    def total_variance(self, k: npt.ArrayLike, expiry: date) -> F64:
        """w(k, T) before the shift."""
        T = (expiry - self.asof).days / DAYS_PER_YEAR
        times = self.times
        first, last = float(times[0]), float(times[-1])
        if first >= T:
            return self.slices[0].w(k) * (max(T, 0.0) / first)
        if last <= T:
            return self.slices[-1].w(k) * (T / last)
        i = int(np.searchsorted(times, T, side="right")) - 1
        lam = float((T - times[i]) / (times[i + 1] - times[i]))
        return (1 - lam) * self.slices[i].w(k) + lam * self.slices[i + 1].w(k)

    def w_at(self, k: npt.ArrayLike, T: float) -> F64:
        """Total implied variance at log-moneyness k and T years, the shift included: the
        smooth-in-time form local vol needs."""
        kk = np.asarray(k, dtype=np.float64)
        times = self.times
        first, last = float(times[0]), float(times[-1])
        if first >= T:
            base = self.slices[0].w(kk) * (max(T, 0.0) / first)
        elif last <= T:
            base = self.slices[-1].w(kk) * (T / last)
        else:
            i = int(np.searchsorted(times, T, side="right")) - 1
            lam = (T - times[i]) / (times[i + 1] - times[i])
            base = (1 - lam) * self.slices[i].w(kk) + lam * self.slices[i + 1].w(kk)
        if self.shift == 0.0 or T <= 0:
            return np.asarray(base, dtype=np.float64)
        return np.asarray((np.sqrt(np.maximum(base, 0.0) / T) + self.shift) ** 2 * T, dtype=np.float64)

    def vol(self, strike: float, forward: float, expiry: date) -> float:
        """Black implied vol for `strike` at `expiry` when the forward is `forward`."""
        if strike <= 0 or forward <= 0:
            raise ValueError("a lognormal vol surface needs positive strike and forward")
        k = math.log(strike / forward)
        T = (expiry - self.asof).days / DAYS_PER_YEAR
        if T <= 0:  # expired: the vol no longer matters; report the first slice's
            w0, T0 = float(self.slices[0].w(k)), float(self.times[0])
            return math.sqrt(w0 / T0) + self.shift
        return math.sqrt(max(float(self.total_variance(k, expiry)), 0.0) / T) + self.shift

    def shifted(self, dv: float) -> "VolSurface":
        return replace(self, shift=self.shift + dv)

    def calendar_arbitrage(self, k: npt.ArrayLike = K_GRID) -> bool:
        """True if total variance falls from one expiry to the next at some moneyness."""
        kk = np.asarray(k, dtype=np.float64)
        w = [s.w(kk) for s in self.slices]
        return any(bool(np.any(b < a - 1e-12)) for a, b in pairwise(w))

    def butterfly_arbitrage(self, k: npt.ArrayLike = K_GRID) -> list[date]:
        """Expiries whose slice admits butterfly arbitrage (empty when none)."""
        return [e for e, s in zip(self.expiries, self.slices, strict=True) if s.butterfly_arbitrage(k)]

    @classmethod
    def calibrate(cls, asof: date, quotes: pl.DataFrame, min_quotes: int = 5) -> "VolSurface":
        """Fit one SVI slice per option expiry.

        quotes: expiry (date), strike, forward and vol (Black implied vol), one row per option;
        engines.implied_vols turns option prices into vols. Optional `weight` column (for
        example vega or open interest). Expiries with fewer than `min_quotes` quotes are skipped.
        """
        need = {"expiry", "strike", "forward", "vol"}
        if not need <= set(quotes.columns):
            raise ValueError(f"quotes need columns {sorted(need)}")
        expiries: list[date] = []
        slices: list[SVI] = []
        for (expiry,), q in (
            quotes.filter(pl.col("expiry") > asof).sort("expiry").group_by("expiry", maintain_order=True)
        ):
            if q.height < min_quotes:
                continue
            T = (expiry - asof).days / DAYS_PER_YEAR
            k = np.log(q["strike"].to_numpy() / q["forward"].to_numpy())
            w = q["vol"].to_numpy() ** 2 * T
            weights = q["weight"].to_numpy() if "weight" in q.columns else None
            expiries.append(expiry)
            slices.append(SVI.fit(k, w, weights))
        if not slices:
            raise ValueError(f"no expiry has {min_quotes} or more quotes")
        return cls(asof, tuple(expiries), tuple(slices))


def flat_surface(asof: date, vol: float, expiries: Sequence[date]) -> VolSurface:
    """A surface with the same implied vol everywhere (a, b = vol^2 T, 0)."""
    t = [(e - asof).days / DAYS_PER_YEAR for e in expiries]
    return VolSurface(asof, tuple(expiries), tuple(SVI(vol * vol * T, 0.0, 0.0, 0.0, 0.1) for T in t))
