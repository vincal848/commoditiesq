"""From a hedge to an order: whole contracts, strip hedges by delivery month, and when to roll.

to_contracts     units of hedge -> whole contracts of a root (point value), with the residual.
strip_hedge      a physical exposure by delivery month (a gas utility's monthly purchases) ->
                 contracts in each month's own contract, which leaves only basis risk;
stack_hedge      the same volume stacked in the front contract (one liquid trade, rolled
                 forward): the PnL difference from the strip is the curve's shape moving.
roll_schedule    for each contract, the first day the next contract trades more (volume or
                 open interest): when the market rolls, and how many business days before
                 expiry that is, the evidence for a backtest's roll_offset.
"""

from collections.abc import Mapping
from datetime import date
from itertools import pairwise

import polars as pl

from ..core.schemas import validate
from ..instruments.products import SPECS


def _days(a: date, b: date) -> list[date]:
    return [date.fromordinal(k) for k in range(a.toordinal(), b.toordinal() + 1)]


def to_contracts(units: float, root: str) -> tuple[int, float]:
    """Whole contracts of `root` closest to `units` of hedge quantity (in the units the price
    is quoted per: barrels, MMBtu, bushels), and the unhedged remainder in those units."""
    size = SPECS[root].size
    n = round(units / size)
    return n, units - n * size


def strip_hedge(exposure: Mapping[date, float], root: str, ratio: float = 1.0) -> pl.DataFrame:
    """Contracts to sell (negative) or buy for a long (positive) exposure by delivery month.

    exposure: units per delivery month, keyed by any date in it (a long physical position is
    positive, so the hedge is negative). Returns month, contract, exposure, hedge_units,
    contracts (whole, rounded) and residual."""
    spec = SPECS[root]
    rows = []
    for day, units in sorted(exposure.items()):
        k = spec.contract(day.year, day.month)
        n, rest = to_contracts(-ratio * units, root)
        rows.append({"month": date(day.year, day.month, 1), "contract": k.code, "exposure": units,
                     "hedge_units": -ratio * units, "contracts": n, "residual": rest})  # fmt: skip
    return pl.DataFrame(rows)


def stack_hedge(exposure: Mapping[date, float], root: str, front: date, ratio: float = 1.0) -> pl.DataFrame:
    """The whole strip's volume in the contract delivering in `front`'s month."""
    total = sum(exposure.values())
    k = SPECS[root].contract(front.year, front.month)
    n, rest = to_contracts(-ratio * total, root)
    row = {"month": date(front.year, front.month, 1), "contract": k.code, "exposure": total,
           "hedge_units": -ratio * total, "contracts": n, "residual": rest}  # fmt: skip
    return pl.DataFrame([row])


def roll_schedule(frame: pl.DataFrame, root: str, by: str = "open_interest") -> pl.DataFrame:
    """contract, next_contract, roll_date (first day next's `by` exceeds the contract's),
    expiry, business_days_before_expiry; contracts that expired without being overtaken get a
    null roll_date. Needs futures_settlements with `by` (volume or open_interest) filled."""
    if by not in ("open_interest", "volume"):
        raise ValueError("by is open_interest or volume")
    rows = validate(frame, "futures_settlements").filter(pl.col("root") == root)
    if rows.is_empty():
        raise ValueError(f"no {root} settlements")
    if rows[by].null_count() == rows.height:
        raise ValueError(f"{root} settlements have no {by} (EIA's do not): use exchange or vendor data")
    spec = SPECS[root]
    wide = rows.pivot(on="contract", index="trade_date", values=by, aggregate_function="sum").sort(
        "trade_date"
    )
    starts = dict(rows.select("contract", "delivery_start").unique().iter_rows())
    codes = sorted(starts, key=lambda c: starts[c])
    out = []
    for a, b in pairwise(codes):
        both = wide.select("trade_date", a, b).drop_nulls()
        over = both.filter(pl.col(b) > pl.col(a))
        start = starts[a]
        expiry = spec.contract(start.year, start.month).expiry
        roll = over["trade_date"][0] if over.height else None
        days = None
        if roll is not None:  # exchange business days from the roll day up to expiry
            days = (
                sum(spec.calendar.is_business_day(d) for d in _days(roll, expiry)) - 1
                if roll <= expiry
                else 0
            )
        out.append({"contract": a, "next_contract": b, "roll_date": roll, "expiry": expiry,
                    "business_days_before_expiry": days})  # fmt: skip
    return pl.DataFrame(
        out,
        schema={"contract": pl.String, "next_contract": pl.String, "roll_date": pl.Date, "expiry": pl.Date,
                "business_days_before_expiry": pl.Int64},
    )  # fmt: skip
