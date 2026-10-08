"""Analytics on weather_forecast frames: ensemble spread and run-to-run revisions."""

import polars as pl

_RUN = ["location", "model", "variable", "issued_utc", "valid_utc"]


def ensemble_summary(forecasts: pl.DataFrame) -> pl.DataFrame:
    """Mean, standard deviation and 10th/90th percentiles across members, per run and valid time."""
    return (
        forecasts.group_by(_RUN)
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").std().alias("std"),
            pl.col("value").quantile(0.1).alias("p10"),
            pl.col("value").quantile(0.9).alias("p90"),
            pl.len().alias("members"),
        )
        .sort(_RUN)
    )


def revisions(forecasts: pl.DataFrame) -> pl.DataFrame:
    """Change in each forecast versus the previous run for the same valid time and member.

    Weather-driven markets trade these changes ("the 12z run came in colder"),
    not the levels. The first run seen for a valid time has no revision and is dropped.
    """
    by = ["location", "model", "variable", "member", "valid_utc"]
    return (
        forecasts.sort([*by, "issued_utc"])
        .with_columns(
            pl.col("issued_utc").shift(1).over(by).alias("prev_issued_utc"),
            (pl.col("value") - pl.col("value").shift(1).over(by)).alias("revision"),
        )
        .drop_nulls("revision")
    )
