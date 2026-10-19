# Term-structure vol and calendar spread options

Realised vols in `cq.market` are per contract position, flat in time. A futures contract gets
more volatile as delivery nears (the Samuelson effect), and gas contracts for winter more than
those for summer. `TermVol` captures both, plus the correlation between contracts, and is fitted
to settlements alone.

```python
from datetime import date

import polars as pl

import commoditiesq as cq
from commoditiesq.pricing import TermVol, calendar_spread, contract_vols

asof = date(2024, 4, 5)
settles = cq.get("futures_settlements", "eia", start=date(2015, 1, 1), end=asof, roots=("NG",), contracts=4)
known = settles.filter(pl.col("available_utc") <= pl.lit(asof).cast(pl.Datetime("us", "UTC")))
model = TermVol.fit(known, "NG")
print(model)
```

The Black vol of an option depends on how long it lives and how close its contract is to
delivery. Options expiring in late June, on contracts one to four months further out:

```python
deliveries = [date(2024, m, 1) for m in (7, 8, 9, 10)]
vols = contract_vols(model, asof, date(2024, 6, 25), deliveries)
print({f"{d:%b}": round(float(v), 3) for d, v in zip(deliveries, vols)})
```

`model.market` writes the model into a market: a vol surface per contract code (any engine asking
for a vol at an expiry reads the model's) and the correlations between contracts at the spread's
expiry. A call on July minus August gas, struck at the money of the spread:

```python
market = model.market(cq.market(["NG"], asof), "NG", expiry=date(2024, 6, 25))
near, far = "NGN24", "NGQ24"
atm = market.forward(near) - market.forward(far)
option = calendar_spread(near, far, strike=atm, expiry=date(2024, 6, 25))
price = cq.price(option, market)
print(f"{near} - {far}, strike {atm:.3f}: {price:.4f} $/MMBtu, corr {market.corr(near, far):.4f}")
```
