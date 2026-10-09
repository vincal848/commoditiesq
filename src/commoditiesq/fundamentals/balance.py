"""Supply/demand balance sheets and a weekly stock-change estimate built from them.

A balance is an identity: supply + adjustment = disposition. EIA's weekly
petroleum balance (dataset petroleum_supply) reports every line, and the
adjustment ("unaccounted for crude oil") is whatever makes it close.

The estimate forecasts each flow from earlier weeks and solves the identity
for the stock change. Persistent flows (production, refinery runs) take last
week's value plus their usual seasonal move for the week; noisy ones (trade,
the adjustment) take a trailing mean. Forecasting every flow by a trailing
mean would only reproduce the trailing mean of the stock change itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import polars as pl

from .storage import five_year_stats


def _total(wide: pl.DataFrame, columns: Sequence[str]) -> pl.Series:
    return wide.select(pl.sum_horizontal(pl.col(c) for c in columns).alias("total"))["total"]


@dataclass(frozen=True)
class Balance:
    supply: tuple[str, ...]
    disposition: tuple[str, ...]
    adjustment: str  # the balancing item: supply + adjustment = disposition

    def residual(self, wide: pl.DataFrame) -> pl.Series:
        """Disposition minus supply: the adjustment implied by the other lines."""
        return (_total(wide, self.disposition) - _total(wide, self.supply)).alias("residual")


CRUDE = Balance(
    supply=("crude_production", "crude_transfers", "crude_imports"),
    disposition=("crude_exports", "crude_stock_change", "refinery_crude_input"),
    adjustment="crude_adjustment",
)
# The same identity with the stock change split into commercial and SPR.
CRUDE_COMMERCIAL = Balance(
    supply=CRUDE.supply,
    disposition=("crude_exports", "crude_commercial_change", "crude_spr_change", "refinery_crude_input"),
    adjustment="crude_adjustment",
)
PRODUCTS = Balance(
    supply=("refinery_crude_input", "other_production", "product_imports", "product_transfers"),
    disposition=("product_exports", "product_stock_change", "products_supplied"),
    adjustment="product_adjustment",
)

PERSISTENT = ("crude_production", "refinery_crude_input")  # last week + seasonal move
LAST_VALUE = ("crude_spr_change",)  # policy-driven: carry last week forward


# EIA split these out of the adjustment lines in November 2023; before that they are zero by definition.
_TRANSFERS = ("crude_transfers", "product_transfers")


def to_wide(supply: pl.DataFrame) -> pl.DataFrame:
    """A petroleum_supply frame as one row per week, one column per series."""
    wide = supply.pivot(on="series", index="period_end", values="value").sort("period_end")
    return wide.with_columns(pl.col(c).fill_null(0.0) for c in _TRANSFERS if c in wide.columns)


def solve(wide: pl.DataFrame, balance: Balance, target: str) -> pl.Series:
    """The disposition line `target` implied by every other line, the adjustment included."""
    others = [c for c in balance.disposition if c != target]
    return (_total(wide, [*balance.supply, balance.adjustment]) - _total(wide, others)).alias(target)


def _seasonal_move(wide: pl.DataFrame, column: str) -> pl.Series:
    """Average week-on-week change of `column` in the same ISO week of the previous five years."""
    moves = wide.select("period_end", pl.col(column).diff().alias("value"))
    return wide.select("period_end").join(five_year_stats(moves), on="period_end", how="left")["avg_5y"]


def estimate_stock_change(
    wide: pl.DataFrame,
    first_year: int,
    balance: Balance = CRUDE_COMMERCIAL,
    target: str = "crude_commercial_change",
    window: int = 4,
    persistent: Sequence[str] = PERSISTENT,
    last_value: Sequence[str] = LAST_VALUE,
) -> pl.DataFrame:
    """Out-of-sample estimate of each week's stock change from earlier weeks only (kb/d).

    Rows must be consecutive weeks. Returns period_end, actual, predicted and benchmark (the 5-year
    average change for that week, from earlier years).
    """
    flows = [c for c in (*balance.supply, balance.adjustment, *balance.disposition) if c != target]
    forecast = {}
    for c in flows:
        last = wide[c].shift(1)
        if c in persistent:
            forecast[c] = last + _seasonal_move(wide, c)
        elif c in last_value:
            forecast[c] = last
        else:
            forecast[c] = wide[c].shift(1).rolling_mean(window)
    predicted = solve(pl.DataFrame(forecast), balance, target)
    bench = five_year_stats(wide.select("period_end", pl.col(target).alias("value")))["avg_5y"]
    return (
        pl.DataFrame(
            {
                "period_end": wide["period_end"],
                "actual": wide[target],
                "predicted": predicted,
                "benchmark": bench,
            }
        )
        .filter(pl.col("period_end") >= date(first_year, 1, 1))
        .drop_nulls()
    )
