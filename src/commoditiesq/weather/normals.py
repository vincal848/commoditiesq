"""Climate normals by calendar day, and anomalies against them."""

from collections.abc import Sequence

import polars as pl


def _month_day(date_col: str = "date") -> list[pl.Expr]:
    # 29 Feb is folded into 28 Feb so leap days have a normal.
    day = pl.col(date_col).dt.day()
    month = pl.col(date_col).dt.month()
    return [month.alias("month"), pl.when((month == 2) & (day == 29)).then(28).otherwise(day).alias("day")]


def normals(
    daily: pl.DataFrame,
    last_year: int,
    years: int = 30,
    keys: Sequence[str] = ("station",),
    cols: Sequence[str] = ("hdd", "cdd"),
) -> pl.DataFrame:
    """Mean of `cols` per key and calendar day over the `years` years ending `last_year`.

    Common choices: 30 years (NOAA climate normals), 10 or 15 years (what gas
    and power desks usually trade against, since recent winters run warmer).
    """
    first = last_year - years + 1
    return (
        daily.filter(pl.col("date").dt.year().is_between(first, last_year))
        .with_columns(_month_day())
        .group_by(*keys, "month", "day")
        .agg(
            *[pl.col(c).mean().alias(f"{c}_normal") for c in cols],
            pl.col("date").dt.year().n_unique().alias("n_years"),
        )
        .sort(*keys, "month", "day")
    )


def vs_normal(
    daily: pl.DataFrame,
    normal: pl.DataFrame,
    keys: Sequence[str] = ("station",),
    cols: Sequence[str] = ("hdd", "cdd"),
) -> pl.DataFrame:
    """`daily` with <col>_normal and <col>_anomaly (actual minus normal) columns added."""
    return (
        daily.with_columns(_month_day())
        .join(normal.drop("n_years", strict=False), on=[*keys, "month", "day"], how="left")
        .with_columns(*[(pl.col(c) - pl.col(f"{c}_normal")).alias(f"{c}_anomaly") for c in cols])
        .drop("month", "day")
    )
