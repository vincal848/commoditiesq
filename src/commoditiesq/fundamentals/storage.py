"""Inventories against their recent history: the numbers storage reports are traded on."""

import polars as pl

_KEYS = ("series", "region")


def _keys(frame: pl.DataFrame) -> list[str]:
    return [k for k in _KEYS if k in frame.columns]


def five_year_stats(inventories: pl.DataFrame, years: int = 5) -> pl.DataFrame:
    """Each week against the same ISO week of the previous `years` years (EIA's convention).

    Input: period_end, value (and series / region, if present, as groups).
    Adds avg_5y, min_5y, max_5y, vs_5y (value - avg_5y), vs_5y_pct and
    n_years. Statistics are null unless every one of the previous years has
    that week. ISO week 53 is compared with week 52.
    """
    keys = _keys(inventories)
    base = inventories.select(*keys, "period_end", "value").with_columns(
        pl.col("period_end").dt.iso_year().alias("_year"), pl.col("period_end").dt.week().alias("_week")
    )
    out = base.with_columns(pl.col("_week").clip(upper_bound=52).alias("_match_week"))
    lags = []
    for k in range(1, years + 1):
        lag = base.select(
            *keys,
            (pl.col("_year") + k).alias("_year"),
            pl.col("_week").alias("_match_week"),
            pl.col("value").alias(f"_lag{k}"),
        )
        out = out.join(lag, on=[*keys, "_year", "_match_week"], how="left")
        lags.append(f"_lag{k}")
    n_years = pl.sum_horizontal(pl.col(c).is_not_null() for c in lags)
    complete = n_years == years
    avg = pl.when(complete).then(pl.mean_horizontal(lags))
    return (
        out.with_columns(
            avg.alias("avg_5y"),
            pl.when(complete).then(pl.min_horizontal(lags)).alias("min_5y"),
            pl.when(complete).then(pl.max_horizontal(lags)).alias("max_5y"),
            n_years.cast(pl.Int32).alias("n_years"),
        )
        .with_columns((pl.col("value") - pl.col("avg_5y")).alias("vs_5y"))
        .with_columns((pl.col("vs_5y") / pl.col("avg_5y")).alias("vs_5y_pct"))
        .drop("_year", "_week", "_match_week", *lags)
        .sort(*keys, "period_end")
    )


def weekly_change(inventories: pl.DataFrame) -> pl.DataFrame:
    """Adds `change`: the net injection (+) or withdrawal (-) since the previous report."""
    keys = _keys(inventories)
    ordered = inventories.sort(*keys, "period_end")
    diff = pl.col("value").diff()
    return ordered.with_columns((diff.over(keys) if keys else diff).alias("change"))
