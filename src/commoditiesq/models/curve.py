"""Whole-curve models: PCA of futures returns and the Clewlow-Strickland multi-factor model.

Reference: Clewlow & Strickland (2000), Energy Derivatives: Pricing and Risk
Management, ch. 8: dF(t, T) / F(t, T) = sum_k sigma_k(T - t) dW_k under Q,
with independent W_k and volatility functions of time to maturity, often
estimated by principal components.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

from ..core.schemas import validate
from ..curves import ForwardCurve

F64 = npt.NDArray[np.float64]


def contract_returns(
    frame: pl.DataFrame, root: str, contracts: int | None = None
) -> tuple[npt.NDArray[np.datetime64], F64]:
    """Daily log returns by contract position, always on the same contract.

    Row t, column j: ln(S_t / S_{t-1}) of the contract that is (j+1)-th nearest
    on day t, using that same contract's previous settle, so a roll never shows
    up as a price move. NaN where the contract did not settle on the previous
    trade date or a settle is not positive. The first trade date has no row.
    """
    rows = validate(frame, "futures_settlements").filter(pl.col("root") == root).sort("trade_date")
    dates = rows["trade_date"].unique().sort()
    previous = dict(zip(dates.to_list()[1:], dates.to_list()[:-1], strict=True))
    rows = rows.with_columns(
        pl.col("delivery_start").rank("dense").over("trade_date").cast(pl.Int64).alias("position"),
        pl.col("trade_date").replace_strict(previous, default=None, return_dtype=pl.Date).alias("prev_date"),
        pl.when(pl.col("settle") > 0).then(pl.col("settle").log()).alias("log_settle"),
    )
    if contracts is not None:
        rows = rows.filter(pl.col("position") <= contracts)
    prev = rows.select(
        pl.col("trade_date").alias("prev_date"), "contract", pl.col("log_settle").alias("prev_log_settle")
    )
    with_prev = rows.join(prev, on=["prev_date", "contract"], how="left").drop_nulls("prev_date")
    wide = (
        with_prev.with_columns((pl.col("log_settle") - pl.col("prev_log_settle")).alias("r"))
        .pivot(on="position", index="trade_date", values="r", sort_columns=True)
        .sort("trade_date")
    )
    cols = [c for c in wide.columns if c != "trade_date"]
    returns = wide.select(cols).to_numpy().astype(np.float64)
    return wide["trade_date"].to_numpy().astype("datetime64[D]"), returns


@dataclass(frozen=True, eq=False)
class PCAResult:
    """loadings (m, k): unit columns, largest variance first, each signed so its entries sum >= 0.
    variances (k,): annualized factor variances. explained (k,): share of total variance."""

    loadings: F64
    variances: F64
    explained: F64


def pca(returns: npt.ArrayLike, n_factors: int | None = None, periods_per_year: float = 252.0) -> PCAResult:
    """Principal components of the return covariance (rows: observations, columns: tenors)."""
    r = np.asarray(returns, dtype=np.float64)
    cov = np.cov(r, rowvar=False) * periods_per_year
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, v = np.clip(w[order], 0.0, None), v[:, order]
    v = v * np.where(v.sum(axis=0) < 0, -1.0, 1.0)
    k = n_factors or w.size
    return PCAResult(v[:, :k], w[:k], w[:k] / w.sum())


@dataclass(frozen=True, eq=False)
class ClewlowStrickland:
    """Multi-factor lognormal forward-curve model with volatility functions of time to maturity.

    tenors (n,): increasing times to maturity in years. vols (k, n): factor k's
    volatility at each tenor, linearly interpolated (flat beyond the ends).
    """

    tenors: F64
    vols: F64

    def __post_init__(self) -> None:
        tenors = np.asarray(self.tenors, dtype=np.float64)
        vols = np.asarray(self.vols, dtype=np.float64)
        if tenors.ndim != 1 or np.any(np.diff(tenors) <= 0):
            raise ValueError("tenors must be 1-D and strictly increasing")
        if vols.ndim != 2 or vols.shape[1] != tenors.size:
            raise ValueError(f"vols must be (n_factors, {tenors.size}), got {vols.shape}")
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "vols", vols)

    @classmethod
    def from_pca(cls, result: PCAResult, tenors: npt.ArrayLike) -> "ClewlowStrickland":
        """Factor k's vol at each tenor: loading x sqrt(annualized variance)."""
        return cls(np.asarray(tenors, dtype=np.float64), (result.loadings * np.sqrt(result.variances)).T)

    def sigma(self, tau: npt.ArrayLike) -> F64:
        """(k, ...) factor vols at times to maturity tau."""
        t = np.asarray(tau, dtype=np.float64)
        return np.stack([np.interp(t, self.tenors, v) for v in self.vols])

    def evolve(
        self,
        curve: ForwardCurve,
        times: npt.ArrayLike,
        n_paths: int,
        seed: int | np.random.Generator | None = None,
    ) -> F64:
        """Simulated forward prices (n_paths, n_times, n_contracts) under Q.

        A contract moves until its delivery start, then stays fixed. Each step
        uses the vol at the step's midpoint and the matching -1/2 variance
        drift, so every forward is an exact martingale.
        """
        t = np.asarray(times, dtype=np.float64)
        if t.ndim != 1 or t[0] != 0.0 or np.any(np.diff(t) <= 0):
            raise ValueError("times must be 1-D, start at 0 and increase")
        rng = np.random.default_rng(seed)
        maturity = (curve.delivery_start - np.datetime64(curve.asof, "D")).astype(np.float64) / 365.0
        log_f = np.tile(np.log(curve.price), (n_paths, 1))
        out = np.empty((n_paths, t.size, maturity.size))
        out[:, 0] = curve.price
        for i in range(t.size - 1):
            t0, t1 = t[i], t[i + 1]
            dt = np.clip(np.minimum(t1, maturity) - t0, 0.0, None)
            a = self.sigma(maturity - (t0 + dt / 2)) * np.sqrt(dt)  # (k, contracts)
            z = rng.standard_normal((n_paths, a.shape[0]))
            log_f += z @ a - 0.5 * (a * a).sum(axis=0)
            out[:, i + 1] = np.exp(log_f)
        return out
