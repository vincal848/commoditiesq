"""Weather-driven demand: daily load (or gas burn) on degree days, weekday and holidays."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

from ..instruments.power import nerc_holidays

F64 = npt.NDArray[np.float64]
WEEKDAYS = ("tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")  # Monday is the baseline
FEATURES = ("intercept", "hdd", "cdd", *WEEKDAYS, "holiday")


def _design(days: pl.DataFrame) -> F64:
    dates = days["date"]
    weekday = (dates.dt.weekday() - 1).to_numpy()  # 0 = Monday
    years = dates.dt.year().unique().to_list()
    holidays = sorted(set().union(*(nerc_holidays(y) for y in years)))
    columns = [
        np.ones(days.height),
        days["hdd"].to_numpy(),
        days["cdd"].to_numpy(),
        *[(weekday == i + 1).astype(np.float64) for i in range(6)],
        dates.is_in(holidays).to_numpy().astype(np.float64),
    ]
    return np.column_stack(columns).astype(np.float64)


@dataclass(frozen=True, eq=False)
class DemandModel:
    """Ordinary least squares: load = b0 + b_hdd HDD + b_cdd CDD + weekday effects + holiday effect.

    Fit with DemandModel.fit(days), where days has date, load_mw, hdd, cdd.
    """

    coef: dict[str, float]
    r2: float
    n_obs: int

    @classmethod
    def fit(cls, days: pl.DataFrame) -> "DemandModel":
        X = _design(days)
        y = days["load_mw"].to_numpy().astype(np.float64)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
        return cls(dict(zip(FEATURES, (float(b) for b in beta), strict=True)), r2, days.height)

    def predict(self, days: pl.DataFrame) -> F64:
        return np.asarray(_design(days) @ np.array([self.coef[f] for f in FEATURES]), dtype=np.float64)
