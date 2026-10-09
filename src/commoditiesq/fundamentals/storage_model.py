"""Weekly gas storage estimate from weather: what the Thursday EIA number should be.

change = b0 + b_hdd HDD + b_cdd CDD + annual and semiannual seasonal terms,
with HDD gas-heating-weighted and CDD population-weighted, both summed over
the EIA report week (Saturday through Friday). The benchmark is the 5-year
average change for the same week, the number the market quotes against.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from ..evaluation import walk_forward_splits
from .storage import five_year_stats

F64 = npt.NDArray[np.float64]
FEATURES = ("intercept", "hdd", "cdd", "cos1", "sin1", "cos2", "sin2")


def weekly_degree_days(
    daily: pl.DataFrame,
    period_ends: Sequence[date],
    column: str = "value",
    how: Literal["sum", "max"] = "sum",
) -> pl.DataFrame:
    """Aggregate a daily series over the 7 days ending each period_end (Saturday to Friday for EIA weeks).

    A week with any day missing is null.
    """
    ends = pl.DataFrame({"period_end": list(period_ends)}, schema={"period_end": pl.Date})
    days = ends.with_columns(
        pl.date_ranges(pl.col("period_end") - timedelta(days=6), pl.col("period_end")).alias("date")
    ).explode("date")
    agg = pl.col(column).sum() if how == "sum" else pl.col(column).max()
    joined = days.join(daily.select("date", column), on="date", how="left")
    weekly = joined.group_by("period_end", maintain_order=True).agg(
        pl.when(pl.col(column).count() == 7).then(agg).alias(column)
    )
    return ends.join(weekly, on="period_end", how="left")


def _design(weeks: pl.DataFrame) -> F64:
    phase = 2 * np.pi * (weeks["period_end"].dt.ordinal_day().to_numpy() / 365.25)
    return np.column_stack(
        [
            np.ones(weeks.height),
            weeks["hdd"].to_numpy(),
            weeks["cdd"].to_numpy(),
            np.cos(phase),
            np.sin(phase),
            np.cos(2 * phase),
            np.sin(2 * phase),
        ]
    ).astype(np.float64)


@dataclass(frozen=True, eq=False)
class StorageModel:
    coef: dict[str, float]
    r2: float
    n_obs: int

    @classmethod
    def fit(cls, weeks: pl.DataFrame) -> "StorageModel":
        """Ordinary least squares on period_end, change, hdd, cdd."""
        X = _design(weeks)
        y = weeks["change"].to_numpy().astype(np.float64)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
        return cls(dict(zip(FEATURES, (float(b) for b in beta), strict=True)), r2, weeks.height)

    def predict(self, weeks: pl.DataFrame) -> F64:
        return np.asarray(_design(weeks) @ np.array([self.coef[f] for f in FEATURES]), dtype=np.float64)


def walk_forward(weeks: pl.DataFrame, first_year: int) -> pl.DataFrame:
    """Out-of-sample estimates: each year predicted by a model fit on all earlier weeks only.

    Returns period_end, change, predicted and benchmark (the 5-year average change for
    that week, which also uses only earlier years).
    """
    stats = five_year_stats(weeks.select("period_end", pl.col("change").alias("value")))
    bench = stats.select("period_end", pl.col("avg_5y").alias("benchmark"))
    ends = weeks["period_end"].to_numpy()
    years = range(first_year, weeks["period_end"].max().year + 1)  # type: ignore[union-attr]
    frames = []
    for train, test in walk_forward_splits(ends, [np.datetime64(f"{y}-01-01") for y in years]):
        if not test.any():
            continue
        tested = weeks.filter(pl.Series(test))
        predicted = StorageModel.fit(weeks.filter(pl.Series(train))).predict(tested)
        frames.append(tested.select("period_end", "change").with_columns(pl.Series("predicted", predicted)))
    return pl.concat(frames).join(bench, on="period_end", how="inner").drop_nulls("benchmark")
