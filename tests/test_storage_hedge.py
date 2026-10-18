"""Storage plan, hedge and deltas.

Goals:
- intrinsic_plan is the exact optimal schedule on today's curve: its value equals
  the C++ intrinsic value, its cash flows add back up to that value, and it
  respects capacity, rates and the start and end inventory;
- hedge() gives the forward position per curve period (long where gas is
  injected, short where withdrawn), netting to the change in inventory;
- deltas: intrinsic deltas equal the plan's discounted net exposure per period;
  LSMC deltas (common random numbers) approach them as volatility goes to zero.
"""

import math
from datetime import timedelta

import numpy as np
import pytest
from test_lsmc import MARKET, STORAGE

from commoditiesq.pricing import StorageContract
from commoditiesq.pricing.engines import LSMC
from commoditiesq.pricing.engines.lsmc import hedge

ENGINE = LSMC(kappa=5.0, sigma=0.5, levels=26)


def test_plan_value_is_the_intrinsic_value() -> None:
    plan = ENGINE.intrinsic_plan(STORAGE, MARKET)
    assert plan.value == pytest.approx(ENGINE.intrinsic(STORAGE, MARKET), rel=1e-12)


def test_plan_cash_flows_add_up() -> None:
    plan = ENGINE.intrinsic_plan(STORAGE, MARKET)
    total = 0.0
    for d, move in zip(plan.days, plan.injection, strict=True):
        F = MARKET.forward("NG", on=d)
        cash = -move * (F + STORAGE.injection_cost) if move > 0 else -move * (F - STORAGE.withdrawal_cost)
        total += cash * math.exp(-MARKET.rate * MARKET.t(d))
    assert total == pytest.approx(plan.value, rel=1e-12)


def test_plan_respects_the_contract() -> None:
    plan = ENGINE.intrinsic_plan(STORAGE, MARKET)
    inv = np.asarray(plan.inventory)
    assert inv[0] == STORAGE.initial_inventory
    assert inv[-1] == pytest.approx(STORAGE.final_inventory)
    assert inv.min() >= -1e-9
    assert inv.max() <= STORAGE.capacity + 1e-9
    moves = np.diff(inv)
    assert np.allclose(moves, plan.injection)
    assert moves.max() <= STORAGE.max_injection + 1e-9
    assert moves.min() >= -STORAGE.max_withdrawal - 1e-9
    assert len(plan.days) == (STORAGE.end - STORAGE.start).days + 1


def test_hedge_is_long_summer_short_winter() -> None:
    plan = ENGINE.intrinsic_plan(STORAGE, MARKET)
    h = hedge(plan, MARKET.curves["NG"])
    by_label = dict(zip(h["label"], h["position"], strict=True))
    assert sum(by_label.values()) == pytest.approx(STORAGE.final_inventory - STORAGE.initial_inventory)
    assert by_label["2026-05"] > 0  # cheapest month: buy forward
    assert by_label["2027-01"] < 0  # dearest: sell forward


def test_intrinsic_deltas_are_the_discounted_exposure() -> None:
    plan = ENGINE.intrinsic_plan(STORAGE, MARKET)
    deltas = ENGINE.deltas(STORAGE, MARKET, intrinsic=True)
    curve = MARKET.curves["NG"]
    for label, start, end in zip(curve.labels, curve.delivery_start, curve.delivery_end, strict=True):
        exposure = sum(
            -move * math.exp(-MARKET.rate * MARKET.t(d))
            for d, move in zip(plan.days, plan.injection, strict=True)
            if start <= np.datetime64(d) <= end
        )
        assert deltas[label] == pytest.approx(exposure, abs=1e-6), label


def test_lsmc_deltas_approach_intrinsic_at_low_vol() -> None:
    quiet = LSMC(kappa=5.0, sigma=1e-6, n_paths=200, levels=26)
    lsmc = quiet.deltas(STORAGE, MARKET)
    exact = ENGINE.deltas(STORAGE, MARKET, intrinsic=True)
    for label in exact:
        assert lsmc[label] == pytest.approx(exact[label], abs=1e-3), label


def test_deltas_need_a_curve() -> None:
    contract = StorageContract("XX", STORAGE.start, STORAGE.start + timedelta(days=30), 10.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="curve"):
        ENGINE.deltas(contract, MARKET)


def test_parallel_deltas_equal_serial() -> None:
    """Bump revaluations run on threads (the C++ kernel releases the GIL); results must not change."""
    engine = LSMC(kappa=5.0, sigma=0.5, n_paths=500, levels=26, seed=3)
    serial = engine.deltas(STORAGE, MARKET, workers=1)
    parallel = engine.deltas(STORAGE, MARKET, workers=4)
    assert serial == parallel


def test_default_deltas_are_physical_and_seed_stable() -> None:
    """A period's net hedge cannot exceed the facility's capacity. With a tiny bump the
    LSMC deltas difference Monte Carlo noise and break that bound (the old 1e-4 default
    gave deltas over 3x capacity)."""
    runs = [
        LSMC(kappa=5.0, sigma=0.5, n_paths=2000, levels=26, seed=s).deltas(STORAGE, MARKET) for s in (1, 2, 3)
    ]
    deltas = np.array([list(r.values()) for r in runs])
    assert np.abs(deltas).max() <= STORAGE.capacity
    spread = deltas.std(axis=0)
    assert np.median(spread / np.abs(deltas.mean(axis=0))) < 0.3


def test_off_grid_quantities_rejected() -> None:
    """Rates and inventories off the inventory grid used to be floored silently, which
    changes the contract (here 2.5 grid steps a day became 2)."""
    contract = StorageContract("NG", STORAGE.start, STORAGE.start + timedelta(days=30), 10.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="multiple of the inventory grid"):
        LSMC(kappa=5.0, sigma=0.5, levels=26).price(contract, MARKET)
    assert LSMC(kappa=5.0, sigma=0.5, n_paths=200, levels=21).price(contract, MARKET) > 0
