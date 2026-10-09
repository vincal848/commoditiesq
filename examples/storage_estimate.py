"""Estimate the weekly EIA gas storage change from weather, and backtest the estimate.

Data: EIA Lower 48 storage and NOAA CPC gas-weighted HDD / population CDD
(both keyless). Run: python examples/storage_estimate.py
"""

from datetime import date

import polars as pl

import commoditiesq as cq
from commoditiesq.fundamentals import StorageModel, walk_forward, weekly_change, weekly_degree_days

START, today = "2009-12-01", date.today().isoformat()
storage = cq.get("inventories", "eia", start="2010-01-01", end=today, series=["working_gas_lower48"])
weeks = weekly_change(storage).drop_nulls("change").select("period_end", "change")
ends = weeks["period_end"].to_list()


def conus(weighting: str, variable: str) -> pl.DataFrame:
    dd = cq.get("degree_days", "noaa_cpc", start=START, end=today, weighting=weighting, variables=[variable])
    return dd.filter(pl.col("region") == "CONUS")


weeks = weeks.with_columns(
    weekly_degree_days(conus("UtilityGas", "hdd"), ends)["value"].alias("hdd"),
    weekly_degree_days(conus("Population", "cdd"), ends)["value"].alias("cdd"),
).drop_nulls(["hdd", "cdd"])

result = walk_forward(weeks, first_year=2016)
model_mae = float((result["predicted"] - result["change"]).abs().mean())  # type: ignore[arg-type]
bench_mae = float((result["benchmark"] - result["change"]).abs().mean())  # type: ignore[arg-type]
print(f"walk-forward 2016-now, {result.height} weeks")
print(f"MAE {model_mae:.1f} Bcf vs 5-year average {bench_mae:.1f} Bcf")

model = StorageModel.fit(weeks)
latest = weeks.tail(1)
print(
    f"week ending {latest['period_end'][0]}: estimate {model.predict(latest)[0]:+.0f} Bcf, "
    f"reported {latest['change'][0]:+.0f} Bcf (HDD {latest['hdd'][0]:.0f}, CDD {latest['cdd'][0]:.0f})"
)
