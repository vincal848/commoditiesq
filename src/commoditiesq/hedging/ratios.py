"""Minimum-variance hedge ratios, hedge effectiveness and cross-hedge selection.

The minimum-variance hedge of an exposure S with instruments F (Ederington 1979, "The hedging
performance of the new futures markets", Journal of Finance 34(1); Johnson 1960) holds -h of
the hedge per unit of exposure, h = Cov(dS, dF) / Var(dF): the slope of a regression of the
exposure's changes on the hedge's. With several hedges, h solves Cov(dF, dF) h = Cov(dF, dS)
(the multiple regression). Effectiveness is the share of the exposure's variance removed,
1 - Var(dS - h dF) / Var(dS), the regression R^2 in sample.

Pass PRICE changes per unit (dollars per barrel) and h is units of hedge per unit of exposure
(jet fuel in gallons hedged with heating oil in gallons); pass returns and h is dollars of hedge
per dollar of exposure. Use changes over the hedge's horizon (weekly changes for a hedge reviewed weekly):
daily ratios of non-synchronous markets understate the hedge.

rolling_hedge gives ratios known at each date (estimated on the window ending there) and the
out-of-sample effectiveness of trading them, which is the number to judge a hedge by.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class HedgeRatio:
    ratio: float  # units of hedge per unit of exposure (hold minus this to hedge a long)
    effectiveness: float  # share of the exposure's variance removed, in sample
    std_error: float  # of the ratio (OLS)
    correlation: float
    n: int


@dataclass(frozen=True)
class MultiHedge:
    ratios: dict[str, float]
    effectiveness: float
    std_errors: dict[str, float]
    n: int


def _clean(*cols: npt.ArrayLike) -> list[F64]:
    arrs = [np.asarray(c, dtype=np.float64) for c in cols]
    ok = np.logical_and.reduce([np.isfinite(a) for a in arrs])
    return [a[ok] for a in arrs]


def hedge_ratio(exposure: npt.ArrayLike, hedge: npt.ArrayLike) -> HedgeRatio:
    """The minimum-variance ratio of one hedge for an exposure, from paired changes (rows with a
    missing value in either are dropped)."""
    s, f = _clean(exposure, hedge)
    n = s.size
    if n < 3:
        raise ValueError("need at least three paired changes")
    fc, sc = f - f.mean(), s - s.mean()
    vf = float(fc @ fc)
    if vf == 0:
        raise ValueError("the hedge never moves")
    h = float(fc @ sc) / vf
    resid = sc - h * fc
    vs = float(sc @ sc)
    eff = 1 - float(resid @ resid) / vs if vs > 0 else 0.0
    se = math.sqrt(float(resid @ resid) / (n - 2) / vf)
    corr = float(np.corrcoef(s, f)[0, 1]) if vs > 0 else 0.0
    return HedgeRatio(h, eff, se, corr, n)


def multi_hedge(exposure: str, frame: pl.DataFrame, hedges: Sequence[str]) -> MultiHedge:
    """Minimum-variance ratios of several hedges at once (columns of changes in `frame`)."""
    if not hedges:
        raise ValueError("name at least one hedge")
    rows = frame.select(exposure, *hedges).drop_nulls()
    s = rows[exposure].to_numpy().astype(np.float64)
    X = rows.select(hedges).to_numpy().astype(np.float64)
    n, k = X.shape
    if n <= k + 1:
        raise ValueError(f"need more than {k + 1} rows")
    Xc, sc = X - X.mean(axis=0), s - s.mean()
    G = Xc.T @ Xc
    if np.linalg.cond(G) > 1e10:
        raise ValueError("the hedges are collinear (one is a combination of the others)")
    h = np.linalg.solve(G, Xc.T @ sc)
    resid = sc - Xc @ h
    sigma2 = float(resid @ resid) / (n - k - 1)
    se = np.sqrt(np.diag(np.linalg.inv(G)) * sigma2)
    eff = 1 - float(resid @ resid) / float(sc @ sc)
    return MultiHedge(
        dict(zip(hedges, h.tolist(), strict=True)), eff, dict(zip(hedges, se.tolist(), strict=True)), n
    )


def cross_hedge_candidates(
    exposure: str, frame: pl.DataFrame, candidates: Sequence[str] | None = None
) -> pl.DataFrame:
    """Each candidate as a single hedge: candidate, ratio, effectiveness, correlation, std_error,
    n, best first. Candidates default to every other numeric column but `date`."""
    names = candidates or [
        c for c in frame.columns if c not in (exposure, "date") and frame[c].dtype.is_numeric()
    ]
    rows = []
    for c in names:
        r = hedge_ratio(frame[exposure].to_numpy(), frame[c].to_numpy())
        rows.append({"candidate": c, "ratio": r.ratio, "effectiveness": r.effectiveness,
                     "correlation": r.correlation, "std_error": r.std_error, "n": r.n})  # fmt: skip
    return pl.DataFrame(rows).sort("effectiveness", descending=True)


def rolling_hedge(
    frame: pl.DataFrame, exposure: str, hedge: str, window: int = 52, date_col: str = "date"
) -> tuple[pl.DataFrame, float]:
    """Ratios known at each date and the hedge that trades them.

    Returns (date, ratio, hedged) and the out-of-sample effectiveness. The ratio on row t is
    estimated from the `window` changes ending on row t; it hedges the change on row t + 1, so
    hedged[t + 1] = dS[t + 1] - ratio[t] dF[t + 1], and nothing after t is used for it."""
    rows = frame.select(date_col, exposure, hedge).drop_nulls().sort(date_col)
    s, f = rows[exposure].to_numpy().astype(np.float64), rows[hedge].to_numpy().astype(np.float64)
    n = s.size
    if n <= window:
        raise ValueError(f"need more than window={window} rows")
    ratio = np.full(n, np.nan)
    for t in range(window - 1, n):
        ratio[t] = hedge_ratio(s[t - window + 1 : t + 1], f[t - window + 1 : t + 1]).ratio
    hedged = np.full(n, np.nan)
    hedged[1:] = s[1:] - ratio[:-1] * f[1:]
    ok = np.isfinite(hedged)
    base = s[ok]
    eff = 1 - float(np.var(hedged[ok])) / float(np.var(base)) if np.var(base) > 0 else 0.0
    out = pl.DataFrame({date_col: rows[date_col], "ratio": ratio, "hedged": hedged})
    return out, eff
