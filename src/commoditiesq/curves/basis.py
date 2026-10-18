"""Location basis: the price at a location minus a benchmark (Waha - Henry Hub, a power zone
minus its hub, Brent - WTI).

with_basis builds a location's forward curve from a benchmark curve and basis quotes.
monthly_basis measures the historical basis from two price series, seasonal_basis averages it
by calendar month, and basis_curve projects that average onto a benchmark curve, a prior when
no basis is quoted.
"""

from datetime import date

import numpy as np
import polars as pl

from .forward_curve import ForwardCurve


def with_basis(benchmark: ForwardCurve, basis: ForwardCurve) -> ForwardCurve:
    """Location forward = benchmark + basis, over the delivery periods both quote.

    The result carries the basis curve's labels (the location's contracts) and the shared
    unit; both curves must be in the same unit and as of the same date.
    """
    if benchmark.unit != basis.unit:
        raise ValueError(f"units differ ({benchmark.unit} vs {basis.unit}); convert one curve first")
    if benchmark.asof != basis.asof:
        raise ValueError(f"curves are as of different dates ({benchmark.asof} vs {basis.asof})")
    bench = {
        (s, e): p
        for s, e, p in zip(benchmark.delivery_start, benchmark.delivery_end, benchmark.price, strict=True)
    }
    keep = [
        i for i, key in enumerate(zip(basis.delivery_start, basis.delivery_end, strict=True)) if key in bench
    ]
    if not keep:
        raise ValueError("the benchmark quotes none of the basis curve's delivery periods")
    price = np.array([bench[(basis.delivery_start[i], basis.delivery_end[i])] + basis.price[i] for i in keep])
    return ForwardCurve(
        basis.asof,
        tuple(basis.labels[i] for i in keep),
        basis.delivery_start[keep],
        basis.delivery_end[keep],
        price,
        basis.unit,
    )


def monthly_basis(
    frame: pl.DataFrame,
    location: str,
    benchmark: str,
    location_col: str = "location",
    price_col: str = "price",
    time_col: str = "ts_utc",
    tz: str | None = None,
) -> pl.DataFrame:
    """Historical basis by month: month (first day), basis (mean of location - benchmark over
    the timestamps both have) and n (how many). Works on spot_prices as is, and on power_lmp
    with location_col="node", price_col="lmp". Months are taken in `tz` when given (local
    delivery months for power), else in the timestamps' own zone."""
    sides = []
    for name, alias in ((location, "loc"), (benchmark, "bench")):
        side = frame.filter(pl.col(location_col) == name).select(time_col, pl.col(price_col).alias(alias))
        if side.is_empty():
            raise ValueError(f"no {name!r} rows in the frame")
        if side[time_col].is_duplicated().any():
            raise ValueError(f"{name!r} has repeated timestamps; filter to one market first")
        sides.append(side)
    both = sides[0].join(sides[1], on=time_col, how="inner").drop_nulls()
    if both.is_empty():
        raise ValueError(f"{location!r} and {benchmark!r} share no timestamps")
    stamp = pl.col(time_col).dt.convert_time_zone(tz) if tz else pl.col(time_col)
    return (
        both.with_columns(
            stamp.dt.truncate("1mo").dt.date().alias("month"), (pl.col("loc") - pl.col("bench")).alias("d")
        )
        .group_by("month")
        .agg(pl.col("d").mean().alias("basis"), pl.len().cast(pl.Int64).alias("n"))
        .sort("month")
    )


def seasonal_basis(monthly: pl.DataFrame, since: date | None = None) -> pl.DataFrame:
    """Average monthly basis by calendar month: calendar_month (1-12), basis (mean), std
    (across years) and years (how many). `since` keeps months from that date on."""
    m = monthly if since is None else monthly.filter(pl.col("month") >= since)
    return (
        m.group_by(pl.col("month").dt.month().cast(pl.Int8).alias("calendar_month"))
        .agg(
            pl.col("basis").mean(), pl.col("basis").std().alias("std"), pl.len().cast(pl.Int64).alias("years")
        )
        .sort("calendar_month")
    )


def basis_curve(benchmark: ForwardCurve, seasonal: pl.DataFrame, suffix: str = " basis") -> ForwardCurve:
    """A basis curve on the benchmark's delivery periods from a seasonal profile: each period
    takes the average basis of the calendar month it starts in. Periods must not span months
    (monthly or shorter), and every month the curve needs must be in the profile."""
    profile = dict(zip(seasonal["calendar_month"].to_list(), seasonal["basis"].to_list(), strict=True))
    start = benchmark.delivery_start.astype("datetime64[M]")
    end = benchmark.delivery_end.astype("datetime64[M]")
    if np.any(start != end):
        raise ValueError("basis_curve needs periods within one calendar month")
    months = (start.astype(np.int64) % 12 + 1).tolist()
    missing = sorted(set(months) - set(profile))
    if missing:
        raise ValueError(f"the seasonal profile has no basis for calendar months {missing}")
    return ForwardCurve(
        benchmark.asof,
        tuple(f"{label}{suffix}" for label in benchmark.labels),
        benchmark.delivery_start,
        benchmark.delivery_end,
        np.array([profile[m] for m in months], dtype=np.float64),
        benchmark.unit,
    )
