"""Counterparty exposure (EE, PFE, EPE, effective EPE) and CVA for OTC commodity books.

Exposure is the value a netting set would lose if the counterparty defaulted: the positive
part of its net value, less collateral held. It is simulated forward:

    risk factors   each root's forward curve moves by one lognormal factor (a parallel log
                   shift of the whole curve, as in risk.shocked), F_t = F_0 exp(s W_t - s^2 t/2),
                   s the root's vol in the market, roots correlated by market.corr; this is the
                   one-factor-per-commodity model of Pykhtin & Zhu (2007), "A guide to
                   modelling counterparty credit risk", GARP Risk Review 37, applied to curves;
    revaluation    on each grid date, each trade is revalued by its own engine on a market
                   dated that day (rates flat at the start market's), swaps and APOs with the
                   fixings already passed set from the path, options and swaps that have paid
                   dropping out;
    collateral     posted on the previous grid date's value above the threshold (and at least
                   the minimum transfer amount), so the grid step plays the margin period of
                   risk: set it to the MPOR (10 business days is the Basel floor) for a
                   collateralized set.

Measures per grid date: EE (mean exposure), PFE at `quantile`, and over the first year EPE
(time-average EE) and effective EPE (time-average of the running maximum of EE, Basel III
CRE53). CVA = LGD sum_k DF(t_k) EE(t_k) PD(t_{k-1}, t_k), default probabilities from a flat
hazard rate spread / LGD (the credit triangle), independent of exposure (no wrong-way risk).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import numpy.typing as npt
import polars as pl

from ..pricing.market import Market
from ..pricing.products import AveragePriceOption, CommoditySwap
from ..risk.var import Position, root_of

F64 = npt.NDArray[np.float64]
YEAR = 365.0


@dataclass(frozen=True)
class Collateral:
    """A CSA: the counterparty posts value above `threshold`, in steps of at least
    `minimum_transfer`, plus `independent_amount` up front (all in US dollars)."""

    threshold: float = math.inf
    minimum_transfer: float = 0.0
    independent_amount: float = 0.0


@dataclass(frozen=True)
class NettingSet:
    name: str
    positions: Sequence[Position]
    collateral: Collateral = field(default_factory=Collateral)


@dataclass(frozen=True, eq=False)
class ExposureProfile:
    dates: list[date]
    values: F64  # (paths, dates): netting-set value in dollars
    exposure: F64  # (paths, dates): after collateral, floored at 0
    quantile: float

    @property
    def times(self) -> F64:
        return np.array([(d - self.dates[0]).days / YEAR for d in self.dates])

    @property
    def ee(self) -> F64:
        return np.asarray(self.exposure.mean(axis=0), dtype=np.float64)

    @property
    def pfe(self) -> F64:
        return np.asarray(np.quantile(self.exposure, self.quantile, axis=0), dtype=np.float64)

    def _first_year(self) -> tuple[F64, F64]:
        t = self.times
        keep = t <= 1.0 + 1e-12
        return t[keep], self.ee[keep]

    def _year_average(self, x: F64) -> float:
        """sum_k x(t_k) (t_k - t_{k-1}) / horizon over the first year (Basel III CRE53.22)."""
        t, _ = self._first_year()
        if t[-1] == 0:
            return float(x[0])
        return float((x[1 : t.size] * np.diff(t)).sum() / t[-1])

    @property
    def epe(self) -> float:
        """Time-weighted average EE over the first year (or the profile, if shorter)."""
        return self._year_average(self.ee)

    @property
    def effective_epe(self) -> float:
        """Time-weighted average of effective EE (the running maximum of EE), first year."""
        return self._year_average(np.maximum.accumulate(self.ee))

    def table(self) -> pl.DataFrame:
        return pl.DataFrame({"date": self.dates, "ee": self.ee, "pfe": self.pfe})


def _with_fixings(product: object, fixed: dict[tuple[str, date], float], asof: date) -> object:
    """A swap or APO with the fixings before asof set from the path."""
    if isinstance(product, CommoditySwap | AveragePriceOption):
        past = tuple(fixed[(product.underlying, d)] for d in product.fixings if d < asof)
        return replace(product, past_fixings=past)
    return product


def _alive(product: object, asof: date) -> bool:
    for attr in ("pays_on", "expiry"):
        d = getattr(product, attr, None)
        if isinstance(d, date):
            return d >= asof
    return True


def simulate_exposure(
    netting_set: NettingSet,
    market: Market,
    dates: Sequence[date],
    n_paths: int = 2000,
    quantile: float = 0.95,
    seed: int = 0,
) -> ExposureProfile:
    """Simulate the netting set's value and exposure on `dates` (the first is taken to be
    market.asof if it is not). A fixing is set at the path's level on the first grid date on
    or after it, so put a grid date on every fixing date to make the fixings exact."""
    grid = sorted(set(dates) | {market.asof})
    if grid[0] < market.asof:
        raise ValueError("grid dates must be on or after the market's asof")
    pos = list(netting_set.positions)
    roots = sorted({root_of(u, market) for p in pos for u in p.product.underlyings})
    vols = np.array([market.vol(r) for r in roots])
    corr = np.array([[market.corr(a, b) for b in roots] for a in roots])
    chol = np.linalg.cholesky(corr)
    rng = np.random.default_rng(seed)
    times = np.array([(d - market.asof).days / YEAR for d in grid])
    dt = np.diff(times, prepend=0.0)
    # Brownian paths per root: (paths, dates, roots).
    z = rng.standard_normal((n_paths, len(grid), len(roots))) @ chol.T
    W = np.cumsum(z * np.sqrt(dt)[None, :, None], axis=1)
    factor = np.exp(vols[None, None, :] * W - 0.5 * vols[None, None, :] ** 2 * times[None, :, None])

    fixings = sorted({(d, p.product.underlying) for p in pos for d in getattr(p.product, "fixings", ())})
    values = np.zeros((n_paths, len(grid)))
    for i in range(n_paths):
        fixed: dict[tuple[str, date], float] = {}
        for k, d in enumerate(grid):
            m = _market_at(market, roots, factor[i, k], d)
            # Fixings up to and including this grid date are set at this path's level.
            for fd, name in fixings:
                if fd <= d and (name, fd) not in fixed:
                    fixed[(name, fd)] = m.forward(name, on=fd)
            v = 0.0
            for p in pos:
                if not _alive(p.product, d):
                    continue
                product = _with_fixings(p.product, fixed, d)
                v += p.quantity * p.engine.price(product, m) * m.fx_rate(p.currency)
            values[i, k] = v
    exposure = _collateralized(values, netting_set.collateral)
    return ExposureProfile(grid, values, exposure, quantile)


def _market_at(market: Market, roots: Sequence[str], factor: F64, d: date) -> Market:
    scale = dict(zip(roots, factor.tolist(), strict=True))
    forwards = {n: float(f) * scale.get(root_of(n, market), 1.0) for n, f in market.forwards.items()}
    curves = {n: replace(c, price=c.price * scale.get(n, 1.0)) for n, c in market.curves.items()}
    return replace(market, asof=d, forwards=forwards, curves=curves, discount_curve=None, rate=market.rate)


def _collateralized(values: F64, csa: Collateral) -> F64:
    held = np.zeros_like(values)
    if math.isfinite(csa.threshold):
        prev = np.concatenate([np.zeros((values.shape[0], 1)), values[:, :-1]], axis=1)
        call = np.maximum(prev - csa.threshold, 0.0)
        held = np.where(call >= csa.minimum_transfer, call, 0.0)
    return np.maximum(values - held - csa.independent_amount, 0.0)


def cva(profile: ExposureProfile, spread: float, lgd: float = 0.6, rate: float = 0.0) -> float:
    """Unilateral CVA from a flat CDS spread: hazard = spread / LGD, CVA = LGD sum_k DF(t_k)
    EE(t_k) [S(t_{k-1}) - S(t_k)]. EE on the first date (today) has no default before it."""
    if not 0 < lgd <= 1:
        raise ValueError("lgd must be in (0, 1]")
    t = profile.times
    hazard = spread / lgd
    survival = np.exp(-hazard * t)
    pd = survival[:-1] - survival[1:]
    df = np.exp(-rate * t[1:])
    return float(lgd * np.sum(df * profile.ee[1:] * pd))


def grid(start: date, end: date, step_days: int = 30) -> list[date]:
    """Dates from start to end every `step_days` (end included)."""
    out, d = [], start
    while d < end:
        out.append(d)
        d = date.fromordinal(d.toordinal() + step_days)
    out.append(end)
    return out
