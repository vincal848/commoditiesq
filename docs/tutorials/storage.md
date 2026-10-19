# Value a gas storage deal and hedge it

A facility you can fill in spring and empty later is a set of options on the calendar
spread. This values one on the NYMEX Henry Hub curve, finds the hedge, and shows what
ratchets and fuel do to it.

```python
from datetime import date

import commoditiesq as cq
from commoditiesq.pricing import StorageContract
from commoditiesq.pricing.engines import LSMC
from commoditiesq.pricing.engines.lsmc import hedge

asof = date(2024, 4, 5)
market = cq.market(["NG"], asof)
print(market.curves["NG"].to_polars().select("label", "price"))  # May-Aug 2024, in contango

# 100,000 MMBtu of working gas: fill at up to 4,000 a day, withdraw at up to 8,000 a day.
contract = StorageContract(
    "NG",
    date(2024, 5, 1),
    date(2024, 8, 31),
    capacity=100_000,
    max_injection=4_000,
    max_withdrawal=8_000,
    injection_cost=0.01,
    withdrawal_cost=0.01,
)
engine = LSMC(kappa=5.0, sigma=0.6, n_paths=2_000, levels=26, seed=1)  # spot reverts within weeks
```

The intrinsic value is what locking in today's curve earns; LSMC adds the option to react
as prices move.

```python
plan = engine.intrinsic_plan(contract, market)
value, se = engine.price_with_error(contract, market)
print(f"intrinsic {plan.value:,.0f}  LSMC {value:,.0f} +- {se:,.0f}")
print(hedge(plan, market.curves["NG"]))  # MMBtu per month: buy May, sell August
```

The hedge locks in the intrinsic plan; the deltas are the hedge for the full value.

```python
deltas = engine.deltas(contract, market)
for label, d in deltas.items():
    print(f"{label}: {d:,.0f} MMBtu")
```

Real facilities slow down near empty and keep some gas as fuel:

```python
from dataclasses import replace

realistic = replace(contract, withdrawal_ratchets=((0.0, 4_000), (0.3, 8_000)), fuel=0.01)
print(f"with ratchets and 1% fuel: {engine.price(realistic, market):,.0f}")
```
