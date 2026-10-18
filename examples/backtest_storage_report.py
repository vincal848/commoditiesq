"""Point-in-time event study: trade NG around the EIA storage report on the weather estimate.

Enter the front contract at Wednesday's settle against the expected surprise
(estimate vs 5-year average), exit at Thursday's. Orders go in at 14:00 ET,
before the 14:30 ET settlement they fill at. The strategy only ever sees
data that was public at the decision time. Run: python examples/backtest_storage_report.py
"""

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

import commoditiesq as cq
from commoditiesq.backtest import PointInTime, run
from commoditiesq.data.fetchers.eia import weekly_release_utc
from commoditiesq.fundamentals import walk_forward, weekly_change, weekly_degree_days
from commoditiesq.instruments import NG

ET = ZoneInfo("America/New_York")
storage = cq.get("inventories", "eia", start="2010-01-01", end="2024-04-05", series=["working_gas_lower48"])
weeks = weekly_change(storage).drop_nulls("change").select("period_end", "change")
dd = {
    v: cq.get("degree_days", "noaa_cpc", start="2009-12-01", end="2024-04-05", weighting=w, variables=[v])
    for w, v in (("UtilityGas", "hdd"), ("Population", "cdd"))
}
dd = {v: frame.filter(pl.col("region") == "CONUS") for v, frame in dd.items()}
ends = weeks["period_end"].to_list()
weeks = weeks.with_columns(
    weekly_degree_days(dd["hdd"], ends)["value"].alias("hdd"),
    weekly_degree_days(dd["cdd"], ends)["value"].alias("cdd"),
    weekly_degree_days(dd["hdd"], ends, column="available_utc", how="max")["available_utc"].alias("known"),
).drop_nulls(["hdd", "cdd"])
estimates = walk_forward(weeks, 2016).join(weeks.select("period_end", "known"), on="period_end")
estimates = estimates.rename({"known": "available_utc"}).sort("available_utc")

fut = cq.get("futures_settlements", "eia", start="2016-01-01", end="2024-04-05", roots=["NG"], contracts=1)
settled = pl.col("trade_date").dt.combine(pl.time(14, 30)).dt.replace_time_zone(str(ET))
prices = fut.select(
    settled.dt.convert_time_zone("UTC").alias("observed_utc"),  # when each settle was formed
    "available_utc",
    pl.col("contract").alias("asset"),
    pl.col("settle").alias("price"),
)

plan: dict[datetime, date] = {}
decisions: list[datetime] = []
held: dict[str, str] = {}
for friday in estimates["period_end"]:
    release = weekly_release_utc(friday, "gas").astimezone(ET)
    if (release.date(), release.time()) != (friday + timedelta(days=6), time(10, 30)):
        continue  # holiday week: the report moves
    wed = datetime.combine(friday + timedelta(days=5), time(14), ET).astimezone(UTC)
    decisions += [wed, wed + timedelta(days=1)]
    plan[wed] = friday


def strategy(t: datetime, view: dict[str, pl.DataFrame]) -> dict[str, float]:
    if t not in plan:
        return {held.pop("contract"): 0.0} if "contract" in held else {}
    row = view["estimates"].filter(pl.col("period_end") == plan[t])
    live = view["settles"].filter(pl.col("trade_date") == view["settles"]["trade_date"].max())
    if row.is_empty() or live.is_empty():
        return {}
    start = live["delivery_start"][0]
    if NG.contract(start.year, start.month).expiry <= plan[t] + timedelta(days=6):
        return {}
    held["contract"] = live["contract"][0]
    return {held["contract"]: -float(np.sign(row["predicted"][0] - row["benchmark"][0]))}


res = run(strategy, PointInTime({"estimates": estimates, "settles": fut}), prices, decisions)
trades = res.trades.sort("decision_utc")
q, p = trades["qty"].to_numpy(), trades["price"].to_numpy()
per_trade = q[0::2] * (p[1::2] - p[0::2])
t_stat = per_trade.mean() / per_trade.std(ddof=1) * np.sqrt(per_trade.size)
print(
    f"{per_trade.size} round trips, hit rate {np.mean(per_trade > 0):.1%}, total {res.total_pnl:+.3f} $/MMBtu"
)
print(f"t-stat {t_stat:+.2f}  (no edge: the market prices the weather)")
