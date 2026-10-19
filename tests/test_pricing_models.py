"""Heston, Dupire local vol, options on swaps, real options.

Goals:
- Heston: with vanishing vol of vol it is Black-76 at sqrt(theta); it matches a Monte Carlo of
  its own dynamics; puts follow parity; calibration recovers the smile it was given;
- local vol: a flat surface gives a flat local vol and Black prices; a smiled surface is
  repriced by the simulation (that is what Dupire's formula promises); arbitrage raises;
- swap options: Black on the average forward is exact under one lognormal factor (checked by
  simulation, on a non-flat curve); fixings before expiry raise;
- real options: with free switching the asset is a strip of calls (exact on the lattice);
  with no flexibility it is the discounted margin; flexibility only adds value; switching costs
  open a band of inaction (close below, reopen above).
"""

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from commoditiesq.curves import ForwardCurve
from commoditiesq.pricing import (
    AveragePriceOption,
    EuropeanOption,
    Market,
    OperatingAsset,
    SwapOption,
    VolSurface,
    flat_surface,
    swap_strip,
    value_operating_asset,
)
from commoditiesq.pricing.engines import Black76, Heston, LocalVolMC, SwaptionBlack, black76, local_vol

ASOF = date(2024, 4, 5)


def test_heston_reduces_to_black() -> None:
    h = Heston(2.0, 0.09, 1e-4, 0.0, 0.09)
    for K in (60.0, 80.0, 100.0):
        assert h.call(80.0, K, 1.0) == pytest.approx(black76(80.0, K, 0.3, 1.0, 1.0, "call"), rel=1e-5)


def test_heston_matches_its_own_simulation() -> None:
    h = Heston(1.5, 0.12, 0.7, -0.4, 0.09)
    F, K, T = 80.0, 85.0, 1.0
    rng = np.random.default_rng(0)
    n, steps = 200_000, 400
    dt = T / steps
    x, v = np.zeros(n), np.full(n, h.v0)
    for _ in range(steps):  # full-truncation Euler (Lord, Koekkoek & van Dijk 2010)
        z1 = rng.standard_normal(n)
        z2 = h.rho * z1 + math.sqrt(1 - h.rho**2) * rng.standard_normal(n)
        vp = np.maximum(v, 0.0)
        x += -0.5 * vp * dt + np.sqrt(vp * dt) * z1
        v += h.kappa * (h.theta - vp) * dt + h.xi * np.sqrt(vp * dt) * z2
    payoff = np.maximum(F * np.exp(x) - K, 0.0)
    se = payoff.std() / math.sqrt(n)
    assert h.call(F, K, T) == pytest.approx(payoff.mean(), abs=4 * se + 0.01)


def test_heston_parity_and_engine() -> None:
    h = Heston(1.5, 0.12, 0.7, -0.4, 0.09)
    m = Market(asof=ASOF, rate=0.05, forwards={"CL": 80.0})
    call = h.price(EuropeanOption("CL", 75.0, date(2024, 10, 5), "call"), m)
    put = h.price(EuropeanOption("CL", 75.0, date(2024, 10, 5), "put"), m)
    T = m.t(date(2024, 10, 5))
    assert call - put == pytest.approx(math.exp(-0.05 * T) * 5.0)
    assert not Heston(1.0, 0.04, 0.5, 0.0, 0.04).feller
    with pytest.raises(ValueError, match="rho"):
        Heston(1.0, 0.04, 0.5, 1.0, 0.04)


def test_heston_calibration_recovers_its_smile() -> None:
    true = Heston(2.5, 0.1, 0.6, 0.3, 0.07)  # positive rho: an upside skew, as in gas
    rows = []
    for e in (date(2024, 7, 5), date(2024, 10, 5), date(2025, 4, 5)):
        T = (e - ASOF).days / 365
        for K in (2.0, 2.4, 2.8, 3.2, 3.6, 4.0):
            rows.append((e, K, 2.8, true.implied_vol(2.8, K, T)))
    q = pl.DataFrame(rows, schema=["expiry", "strike", "forward", "vol"], orient="row")
    fit = Heston.calibrate(q, ASOF)
    for e, K, F, vol in rows:
        assert fit.implied_vol(F, K, (e - ASOF).days / 365) == pytest.approx(vol, abs=2e-4)


def _smiled() -> VolSurface:
    rows = []
    for e in (date(2024, 7, 5), date(2024, 10, 5), date(2025, 4, 5)):
        for K in np.linspace(55, 110, 23):
            k = math.log(K / 80.0)
            rows.append((e, float(K), 80.0, 0.32 - 0.08 * k + 0.25 * k * k))
    return VolSurface.calibrate(
        ASOF, pl.DataFrame(rows, schema=["expiry", "strike", "forward", "vol"], orient="row")
    )


def test_local_vol_of_a_flat_surface_is_flat() -> None:
    flat = flat_surface(ASOF, 0.3, [date(2024, 10, 5), date(2025, 4, 5)])
    assert local_vol(flat, np.linspace(-0.5, 0.5, 11), 0.4) == pytest.approx(0.3, abs=1e-6)
    m = Market(asof=ASOF, rate=0.05, forwards={"CL": 80.0}, vols={"CL": 0.3}, surfaces={"CL": flat})
    opt = EuropeanOption("CL", 85.0, date(2024, 10, 5))
    assert LocalVolMC(n_paths=100_000).price(opt, m) == pytest.approx(Black76().price(opt, m), rel=0.01)


def test_local_vol_reprices_the_smile() -> None:
    m = Market(asof=ASOF, rate=0.05, forwards={"CL": 80.0}, surfaces={"CL": _smiled()})
    for K in (65.0, 80.0, 95.0):
        opt = EuropeanOption("CL", K, date(2024, 10, 5), "call" if K >= 80 else "put")
        assert LocalVolMC(n_paths=100_000).price(opt, m) == pytest.approx(Black76().price(opt, m), rel=0.012)
    apo = AveragePriceOption("CL", 80.0, tuple(date(2024, 9, d) for d in range(3, 28)))
    v = LocalVolMC(n_paths=20_000).price(apo, m)
    assert 0 < v < Black76().price(EuropeanOption("CL", 80.0, date(2024, 9, 27)), m)  # averaging lowers vol
    with pytest.raises(KeyError, match="surface"):
        LocalVolMC().price(opt, Market(asof=ASOF, rate=0.05, forwards={"CL": 80.0}))
    with pytest.raises(ValueError, match="arbitrage"):
        local_vol(_smiled(), np.array([-3.0, 3.0]), 0.5)  # far wings of the extrapolated fit


def test_swap_option_is_black_on_the_average_forward() -> None:
    curve = ForwardCurve(ASOF, ("CLN24", "CLQ24", "CLU24"),
                         np.array(["2024-07-01", "2024-08-01", "2024-09-01"], dtype="datetime64[D]"),
                         np.array(["2024-07-31", "2024-08-31", "2024-09-30"], dtype="datetime64[D]"),
                         np.array([82.0, 80.0, 78.5]), "USD/bbl")  # fmt: skip
    m = Market(asof=ASOF, rate=0.05, forwards={"CL": 82.0}, vols={"CL": 0.35}, curves={"CL": curve})
    q3 = [s for s in swap_strip("CL", 80.0, ((2024, 7), (2024, 8), (2024, 9)))]
    fixings = tuple(d for s in q3 for d in s.fixings)
    swap = q3[0].__class__("CL", 80.0, fixings)  # one Q3 swap on all the fixings
    opt = SwapOption(swap, date(2024, 6, 25), "call")
    price = SwaptionBlack().price(opt, m)
    A = float(np.mean([m.forward("CL", on=d) for d in fixings]))
    T, s = m.t(date(2024, 6, 25)), 0.35
    rng = np.random.default_rng(1)
    z = rng.standard_normal(1_000_000)
    payoff = np.maximum(A * np.exp(s * math.sqrt(T) * z - 0.5 * s * s * T) - 80.0, 0.0)
    df = math.exp(-0.05 * m.t(swap.pays_on))
    assert price == pytest.approx(df * payoff.mean(), rel=0.005)
    with pytest.raises(ValueError, match="after the option's expiry"):
        SwapOption(swap, date(2024, 7, 10))


def _tree_call(S: float, K: float, vol: float, r: float, delta: float, dt: float, n: int) -> float:
    """European call on the same CRR lattice, n steps."""
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - delta) * dt) - d) / (u - d)
    j = np.arange(n + 1)
    ST = S * u ** (2 * j - n)
    probs = np.array([math.comb(n, k) for k in j]) * p**j * (1 - p) ** (n - j)
    return math.exp(-r * n * dt) * float((probs * np.maximum(ST - K, 0)).sum())


def test_free_switching_is_a_strip_of_calls() -> None:
    asset = OperatingAsset(capacity=1000.0, variable_cost=70.0)
    v = value_operating_asset(asset, 75.0, 0.35, 0.05, 24, convenience_yield=0.02)
    strip = sum(1000.0 * _tree_call(75.0, 70.0, 0.35, 0.05, 0.02, 1 / 12, t) for t in range(24))
    assert v.open == pytest.approx(strip, rel=1e-10)
    assert v.closed == pytest.approx(v.open)


def test_no_flexibility_is_the_discounted_margin() -> None:
    rigid = OperatingAsset(capacity=1000.0, variable_cost=70.0, close_cost=1e12, reopen_cost=1e12)
    v = value_operating_asset(rigid, 75.0, 0.35, 0.05, 24, convenience_yield=0.02)
    dt = 1 / 12
    margin = sum(
        math.exp(-0.05 * t * dt) * 1000.0 * (75.0 * math.exp(0.03 * t * dt) - 70.0) for t in range(24)
    )
    assert v.open == pytest.approx(margin, rel=1e-9)


def test_flexibility_adds_value_and_hysteresis() -> None:
    def value(**kw: float) -> float:
        a = OperatingAsset(capacity=1000.0, variable_cost=70.0, fixed_cost_closed=2000.0, **kw)
        return value_operating_asset(a, 72.0, 0.4, 0.05, 36).open

    free, costly, rigid = (
        value(),
        value(close_cost=50_000.0, reopen_cost=80_000.0),
        value(close_cost=1e12, reopen_cost=1e12),
    )
    assert free > costly > rigid
    a = OperatingAsset(capacity=1000.0, variable_cost=70.0, close_cost=50_000.0, reopen_cost=80_000.0)
    v = value_operating_asset(a, 72.0, 0.4, 0.05, 36)
    both = ~np.isnan(v.close_below) & ~np.isnan(v.reopen_above)
    assert both.any()
    assert (v.close_below[both] < v.reopen_above[both]).all()  # a band where neither switches
    with_salvage = value_operating_asset(OperatingAsset(1000.0, 70.0, salvage=5e6), 40.0, 0.4, 0.05, 36)
    assert with_salvage.open >= 5e6
