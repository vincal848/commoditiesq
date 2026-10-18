"""Continuous futures series: follow the nearest contract and remove roll jumps from history.

The series holds the nearest contract until its roll day (its expiry, or
roll_offset business days earlier on the exchange calendar), then the next.
Back-adjustment rescales (ratio) or shifts (difference) everything before each
roll by the gap between the two contracts on the last day of the old one, so
the latest prices are untouched and no roll shows up as a price move.
"""

from typing import Literal

import polars as pl

from ..core.schemas import validate
from ..instruments.products import SPECS

Adjust = Literal["ratio", "difference", "none"]


def continuous_series(
    frame: pl.DataFrame, root: str, adjust: Adjust = "ratio", roll_offset: int = 0
) -> pl.DataFrame:
    """trade_date, contract, settle (raw) and adjusted, from a futures_settlements frame."""
    if root not in SPECS:
        raise ValueError(f"no contract spec for {root}")
    spec = SPECS[root]
    rows = (
        validate(frame, "futures_settlements")
        .filter(pl.col("root") == root)
        .sort("trade_date", "delivery_start")
    )
    last_held = {
        code: spec.calendar.add_business_days(spec.contract(d.year, d.month).expiry, -roll_offset)
        for code, d in rows.select("contract", "delivery_start").unique().iter_rows()
    }
    price = {(t, c): s for t, c, s in rows.select("trade_date", "contract", "settle").iter_rows()}

    held = []
    for (day,), group in rows.group_by("trade_date", maintain_order=True):
        live = [c for c in group["contract"] if last_held[c] >= day]
        if live:
            held.append((day, live[0], price[(day, live[0])]))

    adjusted = [s for _, _, s in held]
    if adjust != "none":
        factor, offset = 1.0, 0.0
        for i in range(len(held) - 1, 0, -1):
            prev_day, old, old_price = held[i - 1]
            new = held[i][1]
            if new != old:
                if (prev_day, new) not in price:
                    raise ValueError(f"no {new} settle on {prev_day} to adjust the roll from {old}")
                if adjust == "ratio":
                    if old_price <= 0 or price[(prev_day, new)] <= 0:
                        # A ratio through zero or a negative price flips or blows up all history.
                        raise ValueError(
                            f"ratio adjustment needs positive prices at the roll on {prev_day} "
                            f"({old} {old_price}, {new} {price[(prev_day, new)]}); use adjust='difference'"
                        )
                    factor *= price[(prev_day, new)] / old_price
                else:
                    offset += price[(prev_day, new)] - old_price
            adjusted[i - 1] = held[i - 1][2] * factor + offset
    return pl.DataFrame(
        {
            "trade_date": [h[0] for h in held],
            "contract": [h[1] for h in held],
            "settle": [h[2] for h in held],
            "adjusted": adjusted,
        },
        schema={"trade_date": pl.Date, "contract": pl.String, "settle": pl.Float64, "adjusted": pl.Float64},
    )
