# Run a book: blotter, daily MTM, limits, historical stress and margin

A small crude and gas book, marked on two consecutive days of recorded settlements.

```python
from datetime import date

import polars as pl

import commoditiesq as cq
from commoditiesq.desk import (
    Blotter,
    Limit,
    Trade,
    book_summary,
    contracts,
    historical_scenarios,
    limit_report,
    mtm_report,
    scan_range_from_history,
    span_margin,
)
from commoditiesq.pricing import AmericanOption, Future
from commoditiesq.risk import stress

yesterday, today = date(2024, 4, 4), date(2024, 4, 5)
before, market = cq.market(["CL", "NG"], yesterday), cq.market(["CL", "NG"], today)

blotter = Blotter(
    [
        Trade("T1", yesterday, Future("CLM24"), contracts("CL", 5), 86.20, book="crude"),
        Trade("T2", yesterday, Future("CLN24"), -contracts("CL", 3), 85.60, book="crude"),
        Trade(
            "T3",
            today,
            AmericanOption("CLM24", 80.0, date(2024, 5, 16), "put"),
            contracts("CL", 4),
            0.95,
            book="crude",
        ),
        Trade("T4", yesterday, Future("NGK24"), contracts("NG", 2), 1.85, book="gas"),
    ]
)
report = mtm_report(blotter, market, before)
print(report.select("book", "trade_id", "product", "unrealized", "day_pnl"))
print(book_summary(report))
```

Limits on net and gross dollar delta, by root and by book:

```python
limits = [
    Limit("CL net delta", "delta", 1_000_000, root="CL"),
    Limit("crude gross delta", "gross", 900_000, book="crude"),
    Limit("gas net delta", "delta", 50_000, root="NG"),
]
print(limit_report(blotter, market, limits))
```

Historical windows from the library, measured on the front-month history:

```python
history = cq.get("futures_settlements", "eia", start="2008-01-01", end=today, roots=["CL", "NG"], contracts=1)
levels = (
    history.pivot(on="root", index="trade_date", values="settle").rename({"trade_date": "date"}).sort("date")
)
windows = ["2008 crash", "2014 OPEC price war", "2022 Russia-Ukraine", "2021 Winter Storm Uri"]
print(stress(blotter.positions(today), market, historical_scenarios(levels, windows)))
```

An initial-margin estimate on the SPAN grid, with scan ranges from two-day moves:

```python
returns = levels.drop("date").select(pl.all().log().diff()).drop_nulls().tail(500)
scan = scan_range_from_history(returns)
margin = span_margin(
    blotter.positions(today), market, scan, vol_scan={"CL": 0.05, "NG": 0.08}, spread_charge={"CL": 0.30}
)
print(margin.by_root)
print(f"estimated initial margin: ${margin.total:,.0f}")
```
