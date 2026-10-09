"""Value a gas storage contract: intrinsic plan, hedge, LSMC value and monthly deltas.

The forward curve here is illustrative (summer cheap, winter dear); swap in
your own settlements via ForwardCurve.from_settlements. Run:
python examples/value_gas_storage.py
"""

from datetime import date, timedelta

import numpy as np

from commoditiesq.curves import ForwardCurve
from commoditiesq.pricing import Market, StorageContract
from commoditiesq.pricing.engines import LSMC
from commoditiesq.pricing.engines.lsmc import hedge

asof = date(2026, 3, 31)
months = [(2026 + (m - 1) // 12, (m - 1) % 12 + 1) for m in range(4, 16)]
prices = [2.6, 2.5, 2.55, 2.7, 2.75, 2.8, 3.0, 3.5, 4.1, 4.3, 4.0, 3.4]  # $/MMBtu, Apr 2026 - Mar 2027
curve = ForwardCurve(
    asof,
    tuple(f"{y}-{m:02d}" for y, m in months),
    np.array([date(y, m, 1) for y, m in months], dtype="datetime64[D]"),
    np.array(
        [date(y + m // 12, m % 12 + 1, 1) - timedelta(days=1) for y, m in months], dtype="datetime64[D]"
    ),
    np.array(prices),
    "USD/MMBtu",
)
market = Market(asof=asof, rate=0.04, curves={"NG": curve}, forwards={"NG": 3.0}, vols={"NG": 0.5})
# A 1 Bcf (1,000,000 MMBtu) facility: 25 days to fill, 12.5 days to empty.
contract = StorageContract(
    "NG",
    date(2026, 4, 1),
    date(2027, 3, 31),
    capacity=1_000_000,
    max_injection=40_000,
    max_withdrawal=80_000,
    injection_cost=0.02,
    withdrawal_cost=0.02,
)

engine = LSMC(kappa=5.0, sigma=0.5, n_paths=10_000, levels=26, seed=1)
plan = engine.intrinsic_plan(contract, market)
value, se = engine.price_with_error(contract, market)
print(f"intrinsic ${plan.value:,.0f}   LSMC ${value:,.0f} +- {se:,.0f}")
print(f"extrinsic (option) share of value: {1 - plan.value / value:.0%}")

print("hedge (MMBtu per month: + buy forward, - sell forward):")
for label, position in hedge(plan, curve).iter_rows():
    print(f"  {label}  {position:>12,.0f}")

deltas = engine.deltas(contract, market)
print("LSMC delta per month ($ per $1/MMBtu move):")
for label, delta in deltas.items():
    print(f"  {label}  {delta:>12,.0f}")
