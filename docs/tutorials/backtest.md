# Backtest a futures strategy

A carry signal on WTI: hold the front contract long when the curve is backwardated (front
above second) and short when it is in contango. `run_futures` does the contract mechanics:
whole contracts, rolls before expiry, costs, margin and interest.

```python
from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

import polars as pl

import commoditiesq as cq
from commoditiesq.backtest import FuturesCosts, PointInTime, run_futures

ET = ZoneInfo("America/New_York")
settles = cq.get(
    "futures_settlements", "eia", start="2021-01-01", end="2023-12-31", roots=["CL"], contracts=2
)

# When each settlement was formed (14:30 ET): orders only fill at prices formed after they are placed.
settled = pl.col("trade_date").dt.combine(pl.time(14, 30)).dt.replace_time_zone(str(ET))
settles = settles.with_columns(settled.dt.convert_time_zone("UTC").alias("observed_utc"))
```

The strategy sees only what was public when it decides (every Monday at 09:00 ET) and
returns target contracts.

```python
def carry(t: datetime, view: dict[str, pl.DataFrame]) -> dict[str, float]:
    known = view["settles"]
    if known.is_empty():
        return {}
    last = known.filter(pl.col("trade_date") == known["trade_date"].max()).sort("delivery_start")
    if last.height < 2:
        return {}
    front, second = last["settle"][0], last["settle"][1]
    return {"CL": 5 if front > second else -5}


mondays = settles.filter(pl.col("trade_date").dt.weekday() == 1)["trade_date"].unique().sort()
decisions = [datetime.combine(d, time(9), ET).astimezone(UTC) for d in mondays]
result = run_futures(
    carry,
    PointInTime({}),
    settles,
    decisions,
    capital=2_000_000,
    roll_offset=5,
    costs=FuturesCosts(commission=2.5, slippage_ticks=1),
    margin_rate=0.10,
    cash_rate=0.04,
)
print(f"PnL {result.total_pnl:,.0f}  Sharpe {result.sharpe():.2f}  max drawdown {result.max_drawdown:,.0f}")
print(
    f"costs {result.costs:,.0f} on {result.contracts_traded} contracts, margin breaches {result.margin_breaches.height}"
)
print(result.trades.filter(pl.col("reason") == "roll").head(4))
```
