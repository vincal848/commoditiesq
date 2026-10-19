"""Term-structure volatility: the Samuelson effect, delivery-month seasonality and the
correlation between contracts, for options on futures and calendar spread options.

A futures contract gets more volatile as delivery nears (Samuelson 1965), and for gas and power
the winter contracts are more volatile than the summer ones. The instantaneous log-volatility of
the contract delivering at D, at time s, is

    sigma(s; D) = season(month of D) * (sigma_inf + (sigma_0 - sigma_inf) exp(-kappa (D - s)))

and two contracts' log returns are correlated rho(D1, D2) = exp(-beta |D1 - D2|) (years). The
Black vol of an option expiring at T on the contract delivering at D is the root mean of
sigma^2 over [0, T]; the terminal correlation of two contracts at T is their integrated
covariance over the root of the integrated variances, below rho because the near contract's
vol rises faster. Both integrals are in closed form.

TermVol.market() writes these into a Market: a flat-smile VolSurface per contract code (so any
engine asking for a vol at an expiry gets the Black vol to that expiry) and the correlations
between contract codes at a given expiry, which is what Kirk, Margrabe and the Monte Carlo spread
engines read for a calendar spread option (calendar_spread()).

References:
    Samuelson (1965), "Proof that properly anticipated prices fluctuate randomly", Industrial
        Management Review 6(2).
    Clewlow & Strickland (2000), Energy Derivatives: Pricing and Risk Management, chapter 8
        (the exponentially decaying volatility function sigma exp(-alpha (T - t))).
    Schwartz & Smith (2000), "Short-term variations and long-term dynamics in commodity
        prices", Management Science 46(7): the long-run vol sigma_inf.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from itertools import combinations

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.optimize import least_squares

from ..core.schemas import validate
from .market import Market
from .products import Kind, SpreadOption
from .vol import SVI, VolSurface

F64 = npt.NDArray[np.float64]
YEAR = 365.0


def _e1(x: float) -> float:
    """(exp(x) - 1) / x, continuous at 0."""
    return math.expm1(x) / x if abs(x) > 1e-12 else 1.0 + x / 2


@dataclass(frozen=True)
class TermVol:
    """Samuelson vol with a delivery-month multiplier and an exponential correlation in delivery.

    sigma_0: vol at delivery; sigma_inf: vol far from delivery; kappa: decay rate per year.
    season: multiplier by delivery month (1-12; months not given are 1). beta: correlation decay
    per year of delivery distance (0 = perfectly correlated).
    """

    sigma_0: float
    sigma_inf: float
    kappa: float
    season: Mapping[int, float] = field(default_factory=dict)
    beta: float = 0.0

    def __post_init__(self) -> None:
        if self.sigma_0 < 0 or self.sigma_inf < 0:
            raise ValueError("vols must be non-negative")
        if self.kappa < 0 or self.beta < 0:
            raise ValueError("kappa and beta must be non-negative")
        if any(m not in range(1, 13) or v <= 0 for m, v in self.season.items()):
            raise ValueError("season maps months 1-12 to positive multipliers")

    def multiplier(self, delivery: date) -> float:
        return float(self.season.get(delivery.month, 1.0))

    def instantaneous(self, tau: float, delivery: date) -> float:
        """sigma at `tau` years before delivery (tau >= 0)."""
        b = self.sigma_0 - self.sigma_inf
        return self.multiplier(delivery) * (self.sigma_inf + b * math.exp(-self.kappa * max(tau, 0.0)))

    def covariance(self, asof: date, expiry: date, d1: date, d2: date) -> float:
        """Integrated covariance of the two contracts' log prices from asof to expiry (years):

            m1 m2 rho(d1, d2) int_0^T (a + b e^{-k (t1 - s)}) (a + b e^{-k (t2 - s)}) ds
            = m1 m2 rho [a^2 T + a b (e^{-k t1} + e^{-k t2}) (e^{kT} - 1) / k
                         + b^2 e^{-k (t1 + t2)} (e^{2kT} - 1) / (2k)]

        with a = sigma_inf, b = sigma_0 - sigma_inf, t_i the years from asof to delivery i and
        m_i the seasonal multipliers. Contracts stop trading before they deliver, so `expiry`
        may not be after either delivery start."""
        if expiry > min(d1, d2):
            raise ValueError(f"expiry {expiry} is after a delivery start ({min(d1, d2)})")
        T = max((expiry - asof).days / YEAR, 0.0)
        if T == 0.0:
            return 0.0
        a, b, k = self.sigma_inf, self.sigma_0 - self.sigma_inf, self.kappa
        t1, t2 = (d1 - asof).days / YEAR, (d2 - asof).days / YEAR
        e1, e2 = math.exp(-k * t1), math.exp(-k * t2)
        integral = a * a * T + a * b * (e1 + e2) * T * _e1(k * T) + b * b * e1 * e2 * T * _e1(2 * k * T)
        rho = math.exp(-self.beta * abs(t2 - t1))
        return self.multiplier(d1) * self.multiplier(d2) * rho * integral

    def black_vol(self, asof: date, expiry: date, delivery: date) -> float:
        """Black vol of an option expiring at `expiry` on the contract delivering at `delivery`."""
        T = (expiry - asof).days / YEAR
        if T <= 0:
            return self.instantaneous((delivery - asof).days / YEAR, delivery)
        return math.sqrt(self.covariance(asof, expiry, delivery, delivery) / T)

    def correlation(self, asof: date, expiry: date, d1: date, d2: date) -> float:
        """Correlation of the two contracts' log prices at `expiry` (terminal correlation)."""
        v1 = self.covariance(asof, expiry, d1, d1)
        v2 = self.covariance(asof, expiry, d2, d2)
        if v1 <= 0 or v2 <= 0:
            return math.exp(-self.beta * abs((d2 - d1).days) / YEAR)
        c = self.covariance(asof, expiry, d1, d2) / math.sqrt(v1 * v2)
        return max(-1.0, min(1.0, c))

    # ------------------------------------------------------------------ the Market

    def market(
        self,
        market: Market,
        root: str,
        expiry: date | None = None,
        step_days: int = 7,
    ) -> Market:
        """`market` with this model's vols for `root`'s contracts (its curve's labels):

        - surfaces: a flat-smile VolSurface per contract code with a slice every `step_days`
          up to the contract's delivery start, and one at `expiry` (total variance between
          slices is linear, so weekly slices track the closed form to about 1e-3 in vol);
        - correlations between contract codes, terminal at `expiry` (default: the first
          delivery start), for spread options expiring then. Other correlations are kept.
        """
        if root not in market.curves:
            raise KeyError(f"no curve for {root!r}")
        curve = market.curves[root]
        starts = [date.fromisoformat(str(d)) for d in curve.delivery_start.astype("datetime64[D]")]
        live = [(lab, d) for lab, d in zip(curve.labels, starts, strict=True) if d > market.asof]
        if not live:
            raise ValueError(f"every {root} contract on the curve has started delivery")
        surfaces = dict(market.surfaces)
        for label, start in live:
            surfaces[label] = self._surface(market.asof, start, step_days, expiry)
        front = live[0][0]
        surfaces[root] = surfaces[front]  # the root's own name is its front contract (cq.market)
        at = expiry if expiry is not None else live[0][1]
        correlations = dict(market.correlations)
        for (l1, s1), (l2, s2) in combinations(live, 2):
            if at <= min(s1, s2):
                correlations[(l1, l2)] = self.correlation(market.asof, at, s1, s2)
                if l1 == front:
                    correlations[(root, l2)] = correlations[(l1, l2)]
        correlations[(root, front)] = 1.0
        return replace(market, surfaces=surfaces, correlations=correlations)

    def _surface(self, asof: date, delivery: date, step_days: int, exact: date | None) -> VolSurface:
        grid = {delivery}
        d = asof + timedelta(days=step_days)
        while d < delivery:
            grid.add(d)
            d += timedelta(days=step_days)
        if exact is not None and asof < exact < delivery:
            grid.add(exact)  # the spread's own expiry: exact, not interpolated
        expiries = sorted(grid)
        slices = tuple(
            SVI(self.covariance(asof, e, delivery, delivery), 0.0, 0.0, 0.0, 0.1) for e in expiries
        )
        return VolSurface(asof, tuple(expiries), slices)

    # ------------------------------------------------------------------ fitting

    @classmethod
    def fit(
        cls,
        frame: pl.DataFrame,
        root: str,
        seasonal: bool = False,
        tau_bin_days: int = 30,
        min_returns: int = 20,
    ) -> "TermVol":
        """Fit to the daily log returns in futures_settlements (realised vols, no options).

        Returns of one contract between consecutive settles are grouped by time to delivery
        (tau_bin_days wide) and, with seasonal=True, by delivery month; the model's variance per
        year (ACT/365, so a weekend return counts three days) is fitted to each group's mean
        squared return by weighted least squares. The season is normalized to a mean of 1 over
        the months seen. beta is fitted to the correlations of same-day returns of contract
        pairs against the distance between their deliveries.

        Use only settlements known at the fitting date (filter on available_utc first): this
        function does not look at time stamps.
        """
        rows = validate(frame, "futures_settlements").filter(pl.col("root") == root)
        r = (
            rows.sort("contract", "trade_date")
            .with_columns(
                pl.when(pl.col("settle") > 0).then(pl.col("settle").log()).alias("x"),
                ((pl.col("delivery_start") - pl.col("trade_date")).dt.total_days() / YEAR).alias("tau"),
            )
            .with_columns(
                pl.col("x").diff().over("contract").alias("r"),
                (pl.col("trade_date").diff().over("contract").dt.total_days() / YEAR).alias("dt"),
            )
            .drop_nulls(["r", "dt"])
            .filter((pl.col("dt") > 0) & (pl.col("tau") >= 0) & pl.col("r").is_finite())
            .with_columns(
                (pl.col("tau") * YEAR / tau_bin_days).floor().alias("bin"),
                pl.col("delivery_start").dt.month().alias("month"),
            )
        )
        keys = ["bin", "month"] if seasonal else ["bin"]
        groups = (
            r.group_by(keys)
            .agg(
                (pl.col("r").pow(2).sum() / pl.col("dt").sum()).alias("var"),
                pl.col("tau").mean().alias("tau"),
                pl.len().alias("n"),
            )
            .filter(pl.col("n") >= min_returns)
            .sort(keys)
        )
        if groups.height < 3:
            raise ValueError(f"too few {root} return groups to fit ({groups.height}); widen the dates")
        tau = groups["tau"].to_numpy()
        var = groups["var"].to_numpy()
        w = np.sqrt(groups["n"].to_numpy().astype(np.float64))
        months = sorted(set(groups["month"].to_list())) if seasonal else []
        idx = np.array([months.index(m) for m in groups["month"].to_list()]) if seasonal else None

        def model(p: F64) -> F64:
            s0, sinf, k = p[0], p[1], p[2]
            sig = sinf + (s0 - sinf) * np.exp(-k * tau)
            if idx is not None:
                sig = sig * np.exp(p[3:])[idx]
            return np.asarray(sig * sig, dtype=np.float64)

        def resid(p: F64) -> F64:
            out = w * (np.sqrt(model(p)) - np.sqrt(var))
            if idx is not None:  # pin the season's geometric mean to 1
                out = np.append(out, 10.0 * np.sum(p[3:]))
            return np.asarray(out, dtype=np.float64)

        level = float(np.sqrt(np.average(var, weights=w)))
        p0 = np.concatenate([[level, level, 1.0], np.zeros(len(months))])
        lo = np.concatenate([[0.0, 0.0, 0.0], np.full(len(months), -2.0)])
        hi = np.concatenate([[10.0, 10.0, 50.0], np.full(len(months), 2.0)])
        p = least_squares(resid, p0, bounds=(lo, hi)).x
        s0, sinf, k = (float(v) for v in p[:3])
        season: dict[int, float] = {}
        if seasonal:
            mult = np.exp(p[3:])
            scale = float(mult.mean())
            season = {m: float(v / scale) for m, v in zip(months, mult, strict=True)}
            s0, sinf = s0 * scale, sinf * scale
        return cls(s0, sinf, k, season, _fit_beta(r))


def _fit_beta(r: pl.DataFrame, min_days: int = 40) -> float:
    """beta in exp(-beta |D1 - D2|) from same-day return correlations of contract pairs."""
    wide = r.pivot(on="contract", index="trade_date", values="r", aggregate_function="first")
    starts = dict(r.select("contract", "delivery_start").unique().iter_rows())
    codes = [c for c in wide.columns if c != "trade_date"]
    dist, corr, weight = [], [], []
    for a, b in combinations(codes, 2):
        both = wide.select(a, b).drop_nulls()
        if both.height < min_days:
            continue
        c = float(np.corrcoef(both[a].to_numpy(), both[b].to_numpy())[0, 1])
        if not math.isfinite(c):
            continue
        dist.append(abs((starts[b] - starts[a]).days) / YEAR)
        corr.append(min(max(c, 1e-6), 1.0))
        weight.append(both.height)
    if not dist:
        return 0.0
    x, y, wt = np.array(dist), np.log(np.array(corr)), np.array(weight, dtype=np.float64)
    # Least squares of log rho = -beta d through the origin, weighted by days.
    return max(0.0, float(-(wt * x * y).sum() / (wt * x * x).sum()))


def calendar_spread(near: str, far: str, strike: float, expiry: date, kind: Kind = "call") -> SpreadOption:
    """An option on near - far - strike (a call pays when the curve is backwardated by more than
    the strike): a SpreadOption with ratio 1 on two contract codes, "CLZ24" and "CLF25"."""
    return SpreadOption(near, far, 1.0, strike, expiry, kind)


def contract_vols(model: TermVol, asof: date, expiry: date, deliveries: Sequence[date]) -> F64:
    """Black vols to `expiry` for contracts delivering at `deliveries` (a term structure)."""
    return np.array([model.black_vol(asof, expiry, d) for d in deliveries], dtype=np.float64)
