"""Delivered fuel costs to power plants (from the fuel_receipts dataset)."""

from collections.abc import Sequence

import polars as pl


def delivered_fuel_cost(receipts: pl.DataFrame, by: Sequence[str] = ("fuel_group",)) -> pl.DataFrame:
    """Monthly MMBtu-weighted delivered cost ($/MMBtu) per group, over deliveries with a reported cost.

    Returns month, the `by` columns, price and mmbtu (the reported volume the average rests on).
    """
    return (
        receipts.drop_nulls("price")
        .with_columns((pl.col("quantity") * pl.col("heat_content")).alias("mmbtu"))
        .group_by("month", *by)
        .agg(
            ((pl.col("price") * pl.col("mmbtu")).sum() / pl.col("mmbtu").sum()).alias("price"),
            pl.col("mmbtu").sum(),
        )
        .sort("month", *by)
    )
