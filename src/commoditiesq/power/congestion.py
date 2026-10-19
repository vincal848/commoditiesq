"""Congestion and renewables: FTR/CRR valuation, capture prices, capacity revenue.

FTRs (PJM, MISO, NYISO TCCs) and CRRs (ERCOT, CAISO) pay the day-ahead congestion difference
between sink and source for every hour of their block, per MW:

    obligation   sum_h (congestion_sink - congestion_source)      (can be negative)
    option       sum_h max(congestion_sink - congestion_source, 0)

ftr_burn replays a path over past months from the day-ahead LMP history (power_lmp rows with
congestion components) to give the payoff distribution an auction bid is judged against; with
`use="lmp"` it uses the full LMP difference (congestion plus losses) for markets without
components.

A wind or solar plant sells at the hours it produces, so it earns its capture price, the
generation-weighted average price, not the baseload average; the capture rate (capture /
baseload) measures the discount, the profile's shape and its cannibalization in one number.
"""

from datetime import date
from typing import Literal

import numpy as np
import polars as pl

from ..core.schemas import validate
from ..instruments.power import Block


def _hourly_spread(lmp: pl.DataFrame, source: str, sink: str, use: str, tz: str) -> pl.DataFrame:
    rows = validate(lmp, "power_lmp").filter(
        (pl.col("market") == "DA") & pl.col("node").is_in([source, sink])
    )
    wide = (
        rows.pivot(on="node", index="ts_utc", values=use, aggregate_function="mean")
        .drop_nulls()
        .sort("ts_utc")
    )
    missing = {source, sink} - set(wide.columns)
    if missing:
        raise ValueError(f"no day-ahead {use} for {sorted(missing)}")
    return wide.select(
        "ts_utc",
        pl.col("ts_utc").dt.convert_time_zone(tz).alias("local"),
        (pl.col(sink) - pl.col(source)).alias("spread"),
    )


def ftr_burn(
    lmp: pl.DataFrame,
    source: str,
    sink: str,
    block: Block,
    tz: str,
    kind: Literal["obligation", "option"] = "obligation",
    use: Literal["congestion", "lmp"] = "congestion",
) -> pl.DataFrame:
    """month, hours, payoff ($ per MW for the month), mean ($/MWh) for a source-to-sink path.
    tz: the ISO's local time, in which the block's hours are defined."""
    s = _hourly_spread(lmp, source, sink, use, tz)
    s = s.filter(pl.Series(block.mask(s["local"])))
    if kind == "option":
        s = s.with_columns(pl.col("spread").clip(lower_bound=0.0))
    elif kind != "obligation":
        raise ValueError("kind is obligation or option")
    return (
        s.with_columns(pl.col("local").dt.truncate("1mo").dt.date().alias("month"))
        .group_by("month")
        .agg(
            pl.len().alias("hours"),
            pl.col("spread").sum().alias("payoff"),
            pl.col("spread").mean().alias("mean"),
        )
        .sort("month")
    )


def ftr_value(burn: pl.DataFrame, months: list[int] | None = None) -> dict[str, float]:
    """Mean, standard deviation and 5% quantile of the monthly payoffs ($/MW-month), over all
    months or the calendar months given (a summer FTR judged on past summers)."""
    rows = burn if months is None else burn.filter(pl.col("month").dt.month().is_in(months))
    x = rows["payoff"].to_numpy()
    if x.size == 0:
        raise ValueError("no months to value")
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "p05": float(np.quantile(x, 0.05)), "months": float(x.size)}  # fmt: skip


def capture_prices(
    frame: pl.DataFrame, generation: str = "mwh", price: str = "price", time_col: str = "ts", by: str = "1mo"
) -> pl.DataFrame:
    """period, generation, baseload (time-average price), capture (generation-weighted price),
    capture_rate (capture / baseload), revenue, from hourly generation and prices."""
    return (
        frame.with_columns(pl.col(time_col).dt.truncate(by).alias("period"))
        .group_by("period")
        .agg(
            pl.col(generation).sum().alias("generation"),
            pl.col(price).mean().alias("baseload"),
            ((pl.col(generation) * pl.col(price)).sum() / pl.col(generation).sum()).alias("capture"),
            (pl.col(generation) * pl.col(price)).sum().alias("revenue"),
        )
        .with_columns((pl.col("capture") / pl.col("baseload")).alias("capture_rate"))
        .sort("period")
    )


def capacity_revenue(
    mw: float, price_per_mw_day: float, start: date, end: date, accreditation: float = 1.0
) -> float:
    """Capacity payments for a delivery period: accredited MW (nameplate x accreditation, the
    ELCC or UCAP share the market credits) x price ($/MW-day) x days, end inclusive."""
    if not 0 <= accreditation <= 1:
        raise ValueError("accreditation is a share in [0, 1]")
    days = (end - start).days + 1
    return mw * accreditation * price_per_mw_day * days
