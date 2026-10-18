"""Storage realism: inventory-dependent rates (ratchets) and fuel retained on injection.

Goals:
- ratchets that never bind change nothing (bit for bit); binding ones lower the value and the
  optimal plan obeys them on every day;
- fuel lowers the value, and the intrinsic plan's value equals its cash flows priced by hand,
  with injections bought gross of fuel; the hedge buys those gross quantities;
- impossible contracts are rejected (bad fuel, unordered ratchets, off-grid ratchet rates,
  a final inventory the ratchets make unreachable).
"""

import math
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
from test_lsmc import MARKET, STORAGE

from commoditiesq.pricing import StorageContract
from commoditiesq.pricing.engines import LSMC
from commoditiesq.pricing.engines.lsmc import hedge

ENGINE = LSMC(kappa=5.0, sigma=0.5, n_paths=2000, levels=26, seed=1)  # grid spacing 4
SLOW_LOW = ((0.0, 4.0), (0.3, 8.0))  # withdraw 4 a day below 30% full, 8 above


def test_ratchets_that_never_bind_change_nothing() -> None:
    same = replace(STORAGE, injection_ratchets=((0.0, 4.0),), withdrawal_ratchets=((0.0, 8.0),))
    assert ENGINE.price(same, MARKET) == ENGINE.price(STORAGE, MARKET)
    assert ENGINE.intrinsic(same, MARKET) == ENGINE.intrinsic(STORAGE, MARKET)


def test_binding_ratchets_lower_the_value_and_the_plan_obeys_them() -> None:
    slow = replace(STORAGE, withdrawal_ratchets=SLOW_LOW)
    assert ENGINE.intrinsic(slow, MARKET) < ENGINE.intrinsic(STORAGE, MARKET)
    assert ENGINE.price(slow, MARKET) < ENGINE.price(STORAGE, MARKET)
    plan = ENGINE.intrinsic_plan(slow, MARKET)
    start_fill = plan.inventory[:-1] / slow.capacity
    withdrawn = -plan.injection
    assert np.all(withdrawn[start_fill < 0.3 - 1e-12] <= 4.0 + 1e-12)
    assert withdrawn.max() == pytest.approx(8.0)  # the full rate is still used when full enough
    assert np.any((start_fill < 0.3) & (withdrawn > 0))  # and the ratchet actually binds somewhere


def test_fuel_lowers_value_and_the_plan_prices_by_hand() -> None:
    fuel = replace(STORAGE, fuel=0.02)
    assert ENGINE.intrinsic(fuel, MARKET) < ENGINE.intrinsic(STORAGE, MARKET)
    assert ENGINE.price(fuel, MARKET) < ENGINE.price(STORAGE, MARKET)
    plan = ENGINE.intrinsic_plan(fuel, MARKET)
    value = 0.0
    for d, dv, bought in zip(plan.days, plan.injection, plan.purchases, strict=True):
        price = MARKET.forward("NG", on=d)
        injecting = -bought * price - dv * fuel.injection_cost
        cash = injecting if dv > 0 else -dv * (price - fuel.withdrawal_cost)
        value += cash * math.exp(-MARKET.rate * MARKET.t(d))
    assert plan.value == pytest.approx(value, rel=1e-12)
    assert ENGINE.intrinsic(fuel, MARKET) == pytest.approx(plan.value, rel=1e-12)
    # The hedge buys the gross quantity: injected / (1 - fuel).
    positions = hedge(plan, MARKET.curves["NG"])["position"].to_numpy()
    assert positions.sum() == pytest.approx(plan.purchases.sum())
    assert plan.purchases[plan.injection > 0].sum() == pytest.approx(
        plan.injection[plan.injection > 0].sum() / 0.98
    )


def test_impossible_contracts_are_rejected() -> None:
    with pytest.raises(ValueError, match="fuel"):
        replace(STORAGE, fuel=1.0)
    with pytest.raises(ValueError, match="increasing"):
        replace(STORAGE, withdrawal_ratchets=((0.5, 4.0), (0.2, 8.0)))
    with pytest.raises(ValueError, match="grid spacing"):
        ENGINE.price(replace(STORAGE, withdrawal_ratchets=((0.0, 6.0),)), MARKET)
    capped = StorageContract(
        "NG", STORAGE.start, STORAGE.start + timedelta(days=60), capacity=100.0, max_injection=8.0,
        max_withdrawal=8.0, final_inventory=100.0, injection_ratchets=((0.48, 0.0),),
    )  # fmt: skip
    with pytest.raises(ValueError, match="unreachable"):
        ENGINE.intrinsic(capped, MARKET)
