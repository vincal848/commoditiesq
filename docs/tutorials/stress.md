# Stress-test a book

A small energy book: short WTI calls, long WTI puts, long NG futures. Quantities are in the
commodity's own units (40 CL contracts are 40,000 barrels; 30 NG contracts are 300,000 MMBtu).
Where along the curves is it exposed, what do named scenarios do to it, and how did
yesterday's PnL come about?

```python
from datetime import date

import commoditiesq as cq
from commoditiesq.pricing import AmericanOption, Future
from commoditiesq.pricing.engines import Binomial, Black76
from commoditiesq.risk import (
    Position,
    bucket_deltas,
    explain_summary,
    from_history,
    parallel,
    pnl_explain,
    stress,
    twist,
)

day = date(2024, 4, 5)
market = cq.market(["CL", "NG"], day)
book = [
    Position(AmericanOption("CLM24", 90.0, date(2024, 5, 16), "call"), Binomial(500), -40_000),
    Position(AmericanOption("CLM24", 80.0, date(2024, 5, 16), "put"), Binomial(500), 25_000),
    Position(Future("NGN24"), Black76(), 300_000),
]
print(bucket_deltas(book, market).select("underlying", "label", "delta", "dollar_delta"))
```

Scenarios are full revaluations. A move from history uses the front-month change between
two dates:

```python
history = cq.get(
    "futures_settlements", "eia", start="2022-02-01", end="2022-03-31", roots=["CL", "NG"], contracts=1
)
levels = history.pivot(on="root", index="trade_date", values="settle").rename({"trade_date": "date"})
scenarios = [
    parallel("crude -20%, vol +10", {"CL": -0.22}, {"CL": 0.10}),
    parallel("gas +30%", {"NG": 0.26}),
    twist("crude backwardation steepens", "CL", front=0.08, back=0.0, years=0.5),
    from_history("Feb-Mar 2022", levels.select("date", "CL"), date(2022, 2, 25), date(2022, 3, 8)),
]
print(stress(book, market, scenarios))
```

A shock to a root ("CL") moves its whole curve and every contract priced by code ("CLM24")
at that contract's point on the curve; name a contract in the scenario to give it a move of
its own. Finally, yesterday's PnL by source:

```python
yesterday = cq.market(["CL", "NG"], date(2024, 4, 4))
print(explain_summary(pnl_explain(book, yesterday, market)))
```
