"""Clear NYISO load against a stylized supply stack and compare with day-ahead energy prices.

Data: NYISO load and day-ahead LMPs via gridstatus (pip install "commoditiesq[iso]"),
Henry Hub spot via FRED. Run: python examples/merit_order_nyiso.py
"""

import numpy as np
import polars as pl

import commoditiesq as cq
from commoditiesq.fundamentals import SupplyStack, Unit

start, end = "2024-07-08", "2024-07-21"
load = (
    cq.get("load", "gridstatus", start=start, end=end, iso="NYISO", zones=["TOTAL"])
    .with_columns(pl.col("ts_utc").dt.truncate("1h"))
    .group_by("ts_utc")
    .agg(pl.col("load_mw").mean())
)
lmp = cq.get("power_lmp", "gridstatus", start=start, end=end, iso="NYISO", locations=["N.Y.C."])
gas = cq.get("spot_prices", "fred", start="2024-07-01", end=end, locations=["Henry Hub"])

hours = (
    load.join(lmp.select("ts_utc", "energy"), on="ts_utc")
    .with_columns(pl.col("ts_utc").dt.convert_time_zone("America/New_York").dt.date().alias("date"))
    .sort("date")
    .join_asof(gas.select(pl.col("ts_utc").dt.date().alias("date"), pl.col("price").alias("gas")), on="date")
    .sort("ts_utc")
)

# Stylized NYISO summer fleet (NYISO Gold Book scale): set from capacities, not fitted.
stack = SupplyStack(
    [
        Unit("hydro", 3000, 0.0, "free", 0.0),
        Unit("wind", 600, 0.0, "free", 0.0),
        Unit("nuclear", 3300, 10.4, "uranium", 2.0),
        Unit("gas_cc_efficient", 4000, 6.9, "gas", 3.0),
        Unit("gas_cc", 5000, 7.5, "gas", 3.0),
        Unit("gas_steam", 7500, 10.5, "gas", 4.5),
        Unit("gas_ct", 4500, 12.0, "gas", 6.0),
        Unit("oil_ct", 1500, 13.5, "oil", 8.0),
    ]
)
fuel: dict[str, float | np.ndarray] = {
    "free": 0.0,
    "uranium": 0.65,
    "gas": hours["gas"].to_numpy(),
    "oil": 17.0,
}  # $/MMBtu
res = stack.clear(hours["load_mw"].to_numpy(), fuel)
actual = hours["energy"].to_numpy()
print(f"{hours.height} hours: correlation with DA energy {np.corrcoef(res.price, actual)[0, 1]:.2f}")
print(f"mean price: stack {res.price.mean():.1f}  actual {actual.mean():.1f} $/MWh")
units, counts = np.unique(res.marginal, return_counts=True)
print("marginal unit:", dict(zip(units.tolist(), counts.tolist(), strict=True)))
