# Price spread, calendar and average-price options

Everything here comes from one market: forwards, curves, realised vols and correlations.

```python
from datetime import date

import commoditiesq as cq
from commoditiesq.pricing import AmericanOption, AveragePriceOption, SpreadOption

asof = date(2024, 4, 5)
market = cq.market(["CL", "NG"], asof)
```

A calendar spread option pays on the difference between two contracts of the same
commodity; the correlation between contract positions comes from their returns.

```python
calendar = SpreadOption("CLN24", "CLQ24", ratio=1.0, strike=1.0, expiry=date(2024, 6, 14))
print(
    f"CLN24 - CLQ24 call, strike 1: {cq.price(calendar, market):.3f}  corr {market.corr('CLN24', 'CLQ24'):.3f}"
)
```

A cross-commodity spread (crude against gas in energy-equivalent terms: about 5.8 MMBtu per
barrel) and an average-price option fixing on the curve:

```python
switch = SpreadOption("CL", "NG", ratio=5.8, strike=70.0, expiry=date(2024, 6, 1))
print(f"crude-gas switch: {cq.price(switch, market):.2f} $/bbl")
apo = AveragePriceOption("CL", 85.0, tuple(date(2024, 6, d) for d in range(3, 29, 2)))
print(f"June APO, strike 85: {cq.price(apo, market):.2f}")
```

Listed CME options are American; `cq.price` uses a binomial tree for them. Greeks come with
the same default engine:

```python
listed = AmericanOption("CLM24", 80.0, date(2024, 5, 16), "put")
print(f"American put {cq.price(listed, market):.3f}", cq.greeks(listed, market))
```

With an implied vol you trust more than the realised one, override it:

```python
from commoditiesq.quick import with_vols

print(f"at 35% vol: {cq.price(listed, with_vols(market, {'CLM24': 0.35})):.3f}")
```
