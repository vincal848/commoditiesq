"""FuturesPanel: dated log futures prices with each contract's time to expiry, ready for calibration."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import numpy.typing as npt
import polars as pl

from ..core.schemas import validate
from ..instruments.products import SPECS

F64 = npt.NDArray[np.float64]
DAYS_PER_YEAR = 365.0


def year_fraction(dates: npt.NDArray[np.datetime64]) -> F64:
    """Calendar phase in [0, 1): how far through its year each date is."""
    d = dates.astype("datetime64[D]")
    start = d.astype("datetime64[Y]").astype("datetime64[D]")
    length = (start.astype("datetime64[Y]") + np.timedelta64(1, "Y")).astype("datetime64[D]") - start
    return np.asarray((d - start) / length, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class FuturesPanel:
    """T dates x m contracts: log prices and times to expiry (years, ACT/365).

    Derived: dt (years since the previous date, 0 for the first) and phase
    (calendar phase of each contract's expiry, for seasonal models).
    NaN log prices are missing observations.
    """

    dates: npt.NDArray[np.datetime64]
    log_price: F64
    tau: F64
    dt: F64 = field(init=False, repr=False)
    phase: F64 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        dates = np.asarray(self.dates, dtype="datetime64[D]")
        log_price = np.asarray(self.log_price, dtype=np.float64)
        tau = np.asarray(self.tau, dtype=np.float64)
        if log_price.ndim != 2 or tau.shape != log_price.shape or dates.shape != (log_price.shape[0],):
            raise ValueError("dates (T,), log_price (T, m) and tau (T, m) shapes do not match")
        if np.any(np.diff(dates) <= np.timedelta64(0, "D")):
            raise ValueError("dates must be strictly increasing")
        if np.any(tau < 0):
            raise ValueError("tau must be non-negative")
        dt = np.concatenate([[0.0], np.diff(dates).astype(np.float64) / DAYS_PER_YEAR])
        phase = year_fraction(dates)[:, None] + tau
        for name, value in (
            ("dates", dates),
            ("log_price", log_price),
            ("tau", tau),
            ("dt", dt),
            ("phase", phase),
        ):
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def n_obs(self) -> int:
        return int(np.isfinite(self.log_price).sum())

    @classmethod
    def from_settlements(cls, frame: pl.DataFrame, root: str, contracts: int | None = None) -> "FuturesPanel":
        """Nearest `contracts` contracts per trade date from a futures_settlements frame.

        Column j holds the (j+1)-th nearest delivery. Non-positive settles
        (WTI on 20 Apr 2020) have no log price and become missing.
        """
        rows = validate(frame, "futures_settlements").filter(pl.col("root") == root)
        if rows.is_empty():
            raise ValueError(f"no futures_settlements rows for {root}")
        if root not in SPECS:
            raise ValueError(f"no contract spec for {root}; known: {sorted(SPECS)}")
        spec = SPECS[root]
        expiry = {d: spec.contract(d.year, d.month).expiry for d in rows["delivery_start"].unique()}
        rows = rows.with_columns(
            pl.col("delivery_start").rank("dense").over("trade_date").cast(pl.Int64).alias("position"),
            pl.col("delivery_start").replace_strict(expiry, return_dtype=pl.Date).alias("expiry"),
        )
        if contracts is not None:
            rows = rows.filter(pl.col("position") <= contracts)
        rows = rows.with_columns(
            pl.when(pl.col("settle") > 0).then(pl.col("settle").log()).alias("log_settle"),
            ((pl.col("expiry") - pl.col("trade_date")).dt.total_days() / DAYS_PER_YEAR).alias("tau"),
        )
        price = rows.pivot(on="position", index="trade_date", values="log_settle", sort_columns=True).sort(
            "trade_date"
        )
        tau = rows.pivot(on="position", index="trade_date", values="tau", sort_columns=True).sort(
            "trade_date"
        )
        cols = [c for c in price.columns if c != "trade_date"]
        tau_values = tau.select(cols).to_numpy().astype(np.float64)
        if np.isnan(tau_values).any():
            raise ValueError(f"some {root} trade dates are missing contract positions")
        return cls(
            price["trade_date"].to_numpy().astype("datetime64[D]"),
            price.select(cols).to_numpy().astype(np.float64),
            tau_values,
        )

    @classmethod
    def from_spot(
        cls, dates: Sequence[date] | npt.NDArray[np.datetime64], prices: npt.ArrayLike
    ) -> "FuturesPanel":
        """A spot series as a one-column panel with tau = 0 (for historical fits)."""
        p = np.asarray(prices, dtype=np.float64)
        if np.any(p <= 0):
            raise ValueError("spot prices must be positive to take logs")
        d = np.asarray(dates, dtype="datetime64[D]")
        return cls(d, np.log(p)[:, None], np.zeros((p.size, 1)))
