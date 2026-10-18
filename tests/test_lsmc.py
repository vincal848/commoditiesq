"""Least-squares Monte Carlo for physical assets: gas storage and swing contracts.

Goals:
- the C++ backward induction equals the pure-Python oracle bit for bit;
- intrinsic value equals an independent dynamic program on the forward curve,
  and LSMC with (almost) no volatility converges to it;
- storage: option value >= intrinsic (extrinsic >= 0) and grows with volatility;
  unreachable final inventories are rejected;
- swing: K rights on K dates is a strip of European calls on spot; a forced
  exercise of every right is worth the discounted forward minus strike; one
  right among many dates (Bermudan) lies between the best European and the strip;
- tolling: a strip of daily spark spread options, Kirk within 1% of Monte Carlo.
"""

import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest
from reference.lsmc import lsmc_inventory as reference_lsmc

from commoditiesq.curves import ForwardCurve
from commoditiesq.models.calibration import lsmc_inventory
from commoditiesq.pricing import Market, SpreadOption, StorageContract, SwingContract, TollingAgreement
from commoditiesq.pricing.engines import LSMC, Kirk, MonteCarlo, black76

ASOF = date(2026, 3, 31)


# --- kernel --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("degree", "trade", "pay", "ratchets", "buy"),
    [
        (1, 1.0, None, False, 1.0),
        (3, 1.0, None, False, 1.0),
        (2, 0.0, (0.0, 1.5), False, 1.0),
        (2, 1.0, None, True, 1 / (1 - 0.015)),  # level-dependent rates and fuel retention
    ],
)
def test_kernel_matches_reference_bit_for_bit(
    degree: int, trade: float, pay: tuple[float, ...] | None, ratchets: bool, buy: float
) -> None:
    rng = np.random.default_rng(degree)
    n, T, L = 40, 8, 6
    S = 3.0 * np.exp(rng.normal(0, 0.2, (n, T)))
    args: dict[str, Any] = {
        "S": S,
        "F0": np.full(T, 3.0),
        "df": np.full(T, 0.9999),
        "v": np.linspace(0, 10, L),
        "up": np.full((T, L), 1, dtype=np.int64),
        "down": np.full((T, L), 2, dtype=np.int64),
        "lo": np.zeros(T + 1, dtype=np.int64),
        "hi": np.full(T + 1, L - 1, dtype=np.int64),
        "i0": 0,
        "cost_in": 0.01,
        "cost_out": 0.02,
        "degree": degree,
        "ridge": 1e-10,
        "trade": trade,
        "pay": None if pay is None else np.array(pay + (0.0,) * (L - len(pay))),
        "buy": buy,
    }
    if ratchets:
        args["up"][:, 3:] = 0  # no injection above level 2 on these days...
        args["up"][::2, 3:] = 1  # ...except every other day
        args["down"][:, :2] = 1  # slow withdrawal near empty
    args["hi"][-1] = 0  # must end empty
    assert np.array_equal(lsmc_inventory(**args), reference_lsmc(**args))


# --- storage -------------------------------------------------------------------------------------


def _seasonal_curve() -> ForwardCurve:
    """Summer cheap, winter dear: monthly NG-like curve from Apr 2026 to Mar 2027."""
    months = [(2026 + (m - 1) // 12, (m - 1) % 12 + 1) for m in range(4, 16)]
    prices = [2.6, 2.5, 2.55, 2.7, 2.75, 2.8, 3.0, 3.5, 4.1, 4.3, 4.0, 3.4]
    starts = [date(y, m, 1) for y, m in months]
    ends = [date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1) for y, m in months]
    return ForwardCurve(
        ASOF,
        tuple(f"{y}-{m:02d}" for y, m in months),
        np.array(starts, dtype="datetime64[D]"),
        np.array(ends, dtype="datetime64[D]"),
        np.array(prices),
        "USD/MMBtu",
    )


MARKET = Market(
    asof=ASOF, rate=0.04, curves={"NG": _seasonal_curve()}, forwards={"NG": 3.0}, vols={"NG": 0.5}
)
STORAGE = StorageContract(
    "NG",
    start=date(2026, 4, 1),
    end=date(2027, 3, 31),
    capacity=100.0,
    max_injection=4.0,  # a multiple of the grid spacing at 26 and 51 levels
    max_withdrawal=8.0,
    injection_cost=0.02,
    withdrawal_cost=0.02,
)


def _intrinsic_dp(contract: StorageContract, market: Market, levels: int) -> float:
    """Exact dynamic program on the forward curve, written independently of the engine."""
    h = contract.capacity / (levels - 1)
    up, down = round(contract.max_injection / h), round(contract.max_withdrawal / h)
    days = [contract.start + timedelta(days=i) for i in range((contract.end - contract.start).days + 1)]
    df = math.exp(-market.rate / 365)
    final = round(contract.final_inventory / h)
    value = [0.0 if j == final else -math.inf for j in range(levels)]
    for d in reversed(days):
        F = market.forward("NG", on=d)
        new = [-math.inf] * levels
        for i in range(levels):
            for j in range(max(0, i - down), min(levels - 1, i + up) + 1):
                if value[j] == -math.inf:
                    continue
                dv = (j - i) * h
                cash = -dv * (F + contract.injection_cost) if dv > 0 else -dv * (F - contract.withdrawal_cost)
                new[i] = max(new[i], cash + df * value[j])
        value = new
    start = round(contract.initial_inventory / h)
    return value[start] * math.exp(-market.rate * market.t(contract.start))


def test_intrinsic_value_is_the_dynamic_program() -> None:
    engine = LSMC(kappa=5.0, sigma=0.5, levels=51)
    dp = _intrinsic_dp(STORAGE, MARKET, levels=51)
    assert dp > 0  # buy summer, sell winter
    assert engine.intrinsic(STORAGE, MARKET) == pytest.approx(dp, rel=1e-10)
    nearly_deterministic = LSMC(kappa=5.0, sigma=1e-7, n_paths=200, levels=51)
    assert nearly_deterministic.price(STORAGE, MARKET) == pytest.approx(dp, rel=1e-6)


def test_storage_extrinsic_value_is_positive_and_grows_with_volatility() -> None:
    intrinsic = LSMC(kappa=5.0, sigma=0.5, levels=26).intrinsic(STORAGE, MARKET)
    low, low_se = LSMC(kappa=5.0, sigma=0.3, n_paths=4000, levels=26, seed=1).price_with_error(
        STORAGE, MARKET
    )
    high, high_se = LSMC(kappa=5.0, sigma=0.8, n_paths=4000, levels=26, seed=1).price_with_error(
        STORAGE, MARKET
    )
    assert low > intrinsic - 3 * low_se
    assert high > low + 3 * max(low_se, high_se)


def test_unreachable_final_inventory_rejected() -> None:
    # 5 days at 10 a day can reach 50, not 100.
    full_by_end = StorageContract(
        "NG", date(2026, 4, 1), date(2026, 4, 5), capacity=100.0, max_injection=10.0, max_withdrawal=10.0,
        final_inventory=100.0,
    )  # fmt: skip
    with pytest.raises(ValueError, match="unreachable"):
        LSMC(kappa=5.0, sigma=0.5, levels=11).price(full_by_end, MARKET)


# --- swing ---------------------------------------------------------------------------------------

DATES = tuple(date(2026, 6, 1) + timedelta(days=30 * i) for i in range(5))
FLAT = Market(asof=ASOF, rate=0.04, forwards={"NG": 3.0}, vols={"NG": 0.5})


def _spot_call(market: Market, d: date, strike: float, kappa: float, sigma: float) -> float:
    """European call on spot at d: spot is lognormal with the OU factor's variance."""
    t = market.t(d)
    var = sigma**2 * (1 - math.exp(-2 * kappa * t)) / (2 * kappa)
    return black76(market.forward("NG", on=d), strike, math.sqrt(var / t), t, market.discount(t), "call")


def test_swing_with_a_right_per_date_is_a_strip_of_calls() -> None:
    engine = LSMC(kappa=2.0, sigma=0.6, n_paths=20_000, seed=3)
    swing = SwingContract("NG", strike=3.0, exercise_dates=DATES, max_exercises=5)
    value, se = engine.price_with_error(swing, FLAT)
    strip = sum(_spot_call(FLAT, d, 3.0, 2.0, 0.6) for d in DATES)
    assert abs(value - strip) < max(3 * se, 0.01 * strip)


def test_forced_exercise_is_forward_minus_strike() -> None:
    engine = LSMC(kappa=2.0, sigma=0.6, n_paths=20_000, seed=4)
    swing = SwingContract("NG", strike=3.2, exercise_dates=DATES, max_exercises=5, min_exercises=5)
    value, se = engine.price_with_error(swing, FLAT)
    expected = sum(FLAT.discount(FLAT.t(d)) * (3.0 - 3.2) for d in DATES)
    assert abs(value - expected) < 3 * se + 1e-9


def test_single_right_is_bermudan() -> None:
    engine = LSMC(kappa=2.0, sigma=0.6, n_paths=20_000, seed=5)
    one = SwingContract("NG", strike=3.0, exercise_dates=DATES, max_exercises=1)
    value, se = engine.price_with_error(one, FLAT)
    calls = [_spot_call(FLAT, d, 3.0, 2.0, 0.6) for d in DATES]
    assert value > max(calls) - 3 * se
    assert value < sum(calls)


def test_swing_validation() -> None:
    with pytest.raises(ValueError, match="min_exercises"):
        SwingContract("NG", 3.0, DATES, max_exercises=2, min_exercises=3)
    with pytest.raises(ValueError, match="max_exercises"):
        SwingContract("NG", 3.0, DATES, max_exercises=0)


# --- tolling -------------------------------------------------------------------------------------


def test_tolling_is_a_strip_of_spark_spreads() -> None:
    market = Market(
        asof=ASOF, rate=0.04, forwards={"PJM": 60.0, "HH": 3.5}, vols={"PJM": 0.5, "HH": 0.4},
        correlations={("PJM", "HH"): 0.6},
    )  # fmt: skip
    days = tuple(date(2026, 7, 1) + timedelta(days=i) for i in range(10))
    toll = TollingAgreement(
        "PJM", "HH", heat_rate=7.5, vom=5.0, capacity_mw=100.0, days=days, hours_per_day=16
    )
    kirk = Kirk().price(toll, market)
    strip = sum(Kirk().price(SpreadOption("PJM", "HH", 7.5, 5.0, d), market) for d in days) * 100 * 16
    assert kirk == pytest.approx(strip, rel=1e-12)
    mc, se = MonteCarlo(n_paths=200_000, seed=6).price_with_error(toll, market)
    assert abs(kirk - mc) < max(4 * se, 0.01 * mc)
