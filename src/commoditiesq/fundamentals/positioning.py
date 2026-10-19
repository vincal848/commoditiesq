"""Positioning from the CFTC Commitments of Traders, point in time.

net_positioning gives a category's net length (long - short), as a share of open interest,
and its z-score against the trailing `window` reports. Rows keep the report's available_utc,
its actual release time (Friday 15:30 ET, later after holidays and shutdowns), so the measure
cannot be read before it was published. A Tuesday as-of date is not when it was known.
"""

import polars as pl

from ..core.schemas import validate


def net_positioning(
    cot: pl.DataFrame, market_code: str, category: str = "managed_money", window: int = 156
) -> pl.DataFrame:
    """report_date, net, net_share (of open interest), zscore, available_utc.

    zscore is (net_share - mean) / std over the previous `window` reports, the current one
    included; null until `window` reports exist (156 is three years of weekly reports)."""
    if window < 2:
        raise ValueError("window must be >= 2")
    rows = (
        validate(cot, "cot_positions")
        .filter((pl.col("market_code") == market_code) & (pl.col("category") == category))
        .sort("report_date")
    )
    if rows.is_empty():
        raise ValueError(f"no {category} rows for market {market_code}")
    share = (pl.col("long") - pl.col("short")) / pl.col("open_interest")
    return (
        rows.select(
            "report_date",
            (pl.col("long") - pl.col("short")).alias("net"),
            share.alias("net_share"),
            "available_utc",
        )
        .with_columns(
            (
                (pl.col("net_share") - pl.col("net_share").rolling_mean(window))
                / pl.col("net_share").rolling_std(window)
            ).alias("zscore")
        )
        .select("report_date", "net", "net_share", "zscore", "available_utc")
    )
