"""Degree days from hourly temperatures, and weighted regional aggregates."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import polars as pl


def daily_degree_days(
    temps: pl.DataFrame,
    tz: str,
    base_f: float = 65.0,
    min_hours: int = 20,
    keys: Sequence[str] = ("station",),
    time_col: str = "ts_utc",
) -> pl.DataFrame:
    """HDD and CDD per key and local calendar day.

    `temps` is a weather_obs-shaped frame; only variable == "temperature"
    rows are used, and they must be in degC. Daily average temperature is
    (max + min) / 2, the NOAA convention behind published degree days. Days
    with fewer than `min_hours` hourly values are dropped as incomplete.
    West of UTC a local day ends after midnight UTC, so fetch observations
    one day past the last local day you need.

    Returns keys, date, tmax_f, tmin_f, tavg_f, hdd, cdd, n_hours.
    """
    t = temps.filter(pl.col("variable") == "temperature")
    units = t["unit"].unique().to_list()
    if units and units != ["degC"]:
        raise ValueError(f"expected temperatures in degC, got {units}")
    to_f = 9 / 5
    return (
        t.with_columns(pl.col(time_col).dt.convert_time_zone(tz).dt.date().alias("date"))
        .group_by(*keys, "date")
        .agg(
            (pl.col("value").max() * to_f + 32).alias("tmax_f"),
            (pl.col("value").min() * to_f + 32).alias("tmin_f"),
            pl.len().alias("n_hours"),
        )
        .filter(pl.col("n_hours") >= min_hours)
        .with_columns(((pl.col("tmax_f") + pl.col("tmin_f")) / 2).alias("tavg_f"))
        .with_columns(
            (base_f - pl.col("tavg_f")).clip(lower_bound=0).alias("hdd"),
            (pl.col("tavg_f") - base_f).clip(lower_bound=0).alias("cdd"),
        )
        .select(*keys, "date", "tmax_f", "tmin_f", "tavg_f", "hdd", "cdd", "n_hours")
        .sort(*keys, "date")
    )


@dataclass(frozen=True, eq=False)
class Region:
    """A weighted set of stations, e.g. population-weighted for gas demand or load-weighted for power."""

    name: str
    weights: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.weights or any(w <= 0 for w in self.weights.values()):
            raise ValueError("weights must be non-empty and positive")

    def degree_days(self, daily: pl.DataFrame, min_coverage: float = 0.8) -> pl.DataFrame:
        """Weighted tavg_f, hdd and cdd per date from daily_degree_days output.

        On days with stations missing, weights renormalize over the stations
        present; days where present stations carry less than `min_coverage`
        of the total weight are dropped. Weighting HDD directly (not the
        weighted temperature) matches how EIA and NOAA build regional degree days.
        """
        total = sum(self.weights.values())
        w = pl.DataFrame({"station": list(self.weights), "weight": list(self.weights.values())})
        cols = ["tavg_f", "hdd", "cdd"]
        return (
            daily.join(w, on="station")
            .group_by("date")
            .agg(
                *[((pl.col(c) * pl.col("weight")).sum() / pl.col("weight").sum()).alias(c) for c in cols],
                (pl.col("weight").sum() / total).alias("coverage"),
            )
            .filter(pl.col("coverage") >= min_coverage)
            .with_columns(pl.lit(self.name).alias("region"))
            .select("region", "date", *cols, "coverage")
            .sort("date")
        )
