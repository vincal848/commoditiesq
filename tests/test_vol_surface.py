"""Vol surfaces: SVI smiles per expiry, arbitrage checks, calibration, and engines reading them.

Goals:
- SVI recovers known parameters from exact quotes, fits noisy ones to within the noise, and
  finds no smile in flat quotes (the fit can return "nothing here");
- the butterfly check flags Vogt's arbitrageable slice (Gatheral & Jacquier 2014, Example 3.1)
  and passes a normal smile; the calendar check flags total variance falling with maturity;
- the surface interpolates total variance linearly in time at fixed moneyness, holds vols
  outside its expiries, and a flat surface reproduces flat-vol prices in every engine;
- prices -> implied_vols -> calibrate -> prices round-trips;
- bump Greeks on a surface are sticky-moneyness: delta = sticky-strike delta + vega x dsigma/dF.
"""

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from commoditiesq.pricing import (
    SVI,
    AveragePriceOption,
    EuropeanOption,
    Market,
    SpreadOption,
    VolSurface,
    flat_surface,
    greeks,
)
from commoditiesq.pricing.engines import Black76, Kirk, MonteCarlo, TurnbullWakeman, implied_vols
from commoditiesq.risk import shocked

ASOF = date(2026, 1, 2)
E1, E2 = ASOF + timedelta(days=91), ASOF + timedelta(days=365)
T1, T2 = 91 / 365, 1.0
# Crude-like smiles: put skew (rho < 0), more total variance at the later expiry.
S1 = SVI(a=0.018, b=0.06, rho=-0.45, m=0.02, sigma=0.15)
S2 = SVI(a=0.07, b=0.12, rho=-0.40, m=0.03, sigma=0.25)
SURFACE = VolSurface(ASOF, (E1, E2), (S1, S2))
F0 = 70.0


def _market(**overrides: object) -> Market:
    base: dict[str, object] = {
        "asof": ASOF,
        "rate": 0.04,
        "forwards": {"CL": F0},
        "surfaces": {"CL": SURFACE},
    }
    return Market(**{**base, **overrides})  # type: ignore[arg-type]


# --- SVI -----------------------------------------------------------------------------------------


def test_svi_recovers_exact_parameters() -> None:
    k = np.linspace(-0.6, 0.5, 25)
    fit = SVI.fit(k, S2.w(k))
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(fit, name) == pytest.approx(getattr(S2, name), abs=1e-5), name


def test_svi_fits_noisy_vols_to_within_the_noise() -> None:
    rng = np.random.default_rng(1)
    k = np.linspace(-0.6, 0.5, 40)
    vols = np.sqrt(S2.w(k) / T2) + rng.normal(0, 0.002, k.size)  # 0.2 vol points of noise
    fit = SVI.fit(k, vols**2 * T2)
    err = np.sqrt(fit.w(k) / T2) - np.sqrt(S2.w(k) / T2)
    assert np.abs(err).max() < 0.002


def test_svi_finds_no_smile_in_flat_quotes() -> None:
    k = np.linspace(-0.5, 0.5, 21)
    fit = SVI.fit(k, np.full(k.size, 0.3**2 * T2))
    vols = np.sqrt(fit.w(np.linspace(-0.5, 0.5, 101)) / T2)
    assert vols.max() - vols.min() < 1e-4
    assert vols.mean() == pytest.approx(0.3, abs=1e-5)


def test_svi_rejects_impossible_parameters() -> None:
    with pytest.raises(ValueError, match="b >= 0"):
        SVI(0.01, -0.1, 0.0, 0.0, 0.1)
    with pytest.raises(ValueError, match="negative total variance"):
        SVI(-0.1, 0.1, 0.0, 0.0, 0.1)
    with pytest.raises(ValueError, match="at least 5"):
        SVI.fit([0.0, 0.1], [0.04, 0.05])


def test_butterfly_check_flags_vogts_slice() -> None:
    """Gatheral & Jacquier (2014), Example 3.1: a = -0.0410, b = 0.1331, rho = 0.3060,
    m = 0.3586, sigma = 0.4153 has g < 0 near k = 0.9 (negative density)."""
    vogt = SVI(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    assert vogt.butterfly_arbitrage()
    assert not S1.butterfly_arbitrage()
    assert not S2.butterfly_arbitrage()
    assert SURFACE.butterfly_arbitrage() == []


def test_calendar_check() -> None:
    assert not SURFACE.calendar_arbitrage()
    inverted = VolSurface(ASOF, (E1, E2), (S2, S1))  # more variance at the earlier expiry
    assert inverted.calendar_arbitrage()


# --- surface -------------------------------------------------------------------------------------


def test_total_variance_is_linear_in_time_between_slices() -> None:
    mid = ASOF + timedelta(days=200)
    lam = (200 / 365 - T1) / (T2 - T1)
    k = np.array([-0.3, 0.0, 0.2])
    expected = (1 - lam) * S1.w(k) + lam * S2.w(k)
    assert np.allclose(SURFACE.total_variance(k, mid), expected, rtol=0, atol=1e-15)
    # Outside the slices the nearest slice's implied vol is held.
    early, late = ASOF + timedelta(days=30), ASOF + timedelta(days=500)
    assert SURFACE.vol(F0, F0, early) == pytest.approx(math.sqrt(S1.w(0.0)[()] / T1), rel=1e-12)
    assert SURFACE.vol(60.0, F0, late) == pytest.approx(
        math.sqrt(S2.w(math.log(60 / F0))[()] / T2), rel=1e-12
    )


def test_surface_validates_its_slices() -> None:
    with pytest.raises(ValueError, match="increasing"):
        VolSurface(ASOF, (E2, E1), (S1, S2))
    with pytest.raises(ValueError, match="after"):
        VolSurface(ASOF, (ASOF,), (S1,))


def test_market_vol_falls_back_to_flat_and_needs_an_expiry_for_the_surface() -> None:
    m = _market(vols={"CL": 0.3})
    assert m.vol("CL") == 0.3  # no expiry: the flat vol
    assert m.vol("CL", 60.0, E1) == pytest.approx(SURFACE.vol(60.0, F0, E1))
    assert m.vol("CL", expiry=E1) == pytest.approx(SURFACE.vol(F0, F0, E1))  # at the money
    with pytest.raises(KeyError):
        _market().vol("CL")


# --- engines -------------------------------------------------------------------------------------


def test_flat_surface_reproduces_flat_vol_prices() -> None:
    flat = Market(asof=ASOF, rate=0.04, forwards={"CL": F0, "HH": 3.5}, vols={"CL": 0.35, "HH": 0.5},
                  correlations={("CL", "HH"): 0.4})  # fmt: skip
    surf = Market(
        asof=ASOF, rate=0.04, forwards={"CL": F0, "HH": 3.5}, correlations={("CL", "HH"): 0.4},
        surfaces={"CL": flat_surface(ASOF, 0.35, (E1, E2)), "HH": flat_surface(ASOF, 0.5, (E1, E2))},
    )  # fmt: skip
    opt = EuropeanOption("CL", 75.0, E1, "call")
    apo = AveragePriceOption("CL", 72.0, tuple(E1 + timedelta(days=d) for d in range(0, 30, 5)))
    spread = SpreadOption("CL", "HH", 10.0, 30.0, E1)
    for engine, product in ((Black76(), opt), (TurnbullWakeman(), apo), (Kirk(), spread)):
        assert engine.price(product, surf) == pytest.approx(engine.price(product, flat), rel=1e-12)
    mc = MonteCarlo(n_paths=20_000, seed=3)
    assert mc.price(opt, surf) == pytest.approx(mc.price(opt, flat), rel=1e-12)
    for key in ("delta", "vega"):
        assert greeks(Black76(), opt, surf)[key] == pytest.approx(greeks(Black76(), opt, flat)[key], rel=1e-6)


def test_black76_prices_each_strike_at_its_smile_vol() -> None:
    m = _market()
    for strike in (55.0, 70.0, 85.0):
        opt = EuropeanOption("CL", strike, E1, "put")
        at_vol = Market(asof=ASOF, rate=0.04, forwards={"CL": F0}, vols={"CL": SURFACE.vol(strike, F0, E1)})
        assert Black76().price(opt, m) == pytest.approx(Black76().price(opt, at_vol), rel=1e-12)
    # Put skew: the 55 put is priced at a higher vol than the 85 call strike.
    assert SURFACE.vol(55.0, F0, E1) > SURFACE.vol(70.0, F0, E1) > SURFACE.vol(85.0, F0, E1)


def test_prices_to_vols_to_surface_round_trip() -> None:
    strikes = np.linspace(50.0, 95.0, 19)
    options = [
        EuropeanOption("CL", float(K), expiry, "put" if K < F0 else "call")
        for expiry in (E1, E2)
        for K in strikes
    ]
    prices = [Black76().price(o, _market()) for o in options]
    rows = [
        {"expiry": o.expiry, "strike": o.strike, "forward": F0, "price": p, "kind": o.kind}
        for o, p in zip(options, prices, strict=True)
    ]
    quotes = implied_vols(pl.DataFrame(rows), ASOF, rate=0.04)
    fitted = VolSurface.calibrate(ASOF, quotes)
    assert fitted.expiries == (E1, E2)
    refit = _market(surfaces={"CL": fitted})
    for o, p in zip(options, prices, strict=True):
        assert Black76().price(o, refit) == pytest.approx(p, abs=1e-6)


def test_implied_vols_marks_impossible_prices_null() -> None:
    q = pl.DataFrame(
        {
            "expiry": [E1, E1],
            "strike": [60.0, 60.0],
            "forward": [F0, F0],
            "price": [10.5, 1.0],
            "kind": "call",
        }
    )
    vols = implied_vols(q, ASOF, 0.04)["vol"].to_list()
    assert vols[0] is not None
    assert vols[1] is None  # 1.0 is below the call's discounted intrinsic


def test_calibrate_skips_thin_expiries_and_checks_columns() -> None:
    k = np.linspace(-0.4, 0.4, 9)
    thick = pl.DataFrame(
        {"expiry": E2, "strike": F0 * np.exp(k), "forward": F0, "vol": np.sqrt(S2.w(k) / T2)}
    )
    thin = thick.head(3).with_columns(pl.lit(E1).alias("expiry"))
    assert VolSurface.calibrate(ASOF, pl.concat([thin, thick])).expiries == (E2,)
    with pytest.raises(ValueError, match="columns"):
        VolSurface.calibrate(ASOF, thick.drop("vol"))


def test_bump_delta_on_a_surface_is_sticky_moneyness() -> None:
    """Bumping the forward moves the smile with it (the surface is in moneyness), so the bump
    delta adds vega x dsigma/dF (at fixed strike) to Black's sticky-strike delta."""
    m, opt = _market(), EuropeanOption("CL", 62.0, E1, "put")
    sticky_strike = Black76().greeks(opt, m)
    h = 1e-4 * F0
    dsigma_dF = (SURFACE.vol(62.0, F0 + h, E1) - SURFACE.vol(62.0, F0 - h, E1)) / (2 * h)
    bump = greeks(Black76(), opt, m)
    assert bump["delta"] == pytest.approx(
        sticky_strike["delta"] + sticky_strike["vega"] * dsigma_dF, rel=1e-5
    )
    assert bump["vega"] == pytest.approx(
        sticky_strike["vega"], rel=1e-5
    )  # vega bumps shift the whole surface


def test_var_vol_shift_moves_the_surface() -> None:
    m = shocked(_market(), {}, vol_shifts={"CL": 0.05})
    assert m.vol("CL", 60.0, E1) == pytest.approx(SURFACE.vol(60.0, F0, E1) + 0.05)


def test_turnbull_wakeman_reads_the_smile_at_its_strike_and_last_fixing() -> None:
    fixings = tuple(E1 - timedelta(days=d) for d in (20, 15, 10, 5, 0))
    m = _market()
    for strike in (60.0, 78.0):
        apo = AveragePriceOption("CL", strike, fixings, "put")
        at_vol = _market(surfaces={}, vols={"CL": SURFACE.vol(strike, F0, E1)})
        assert TurnbullWakeman().price(apo, m) == pytest.approx(
            TurnbullWakeman().price(apo, at_vol), rel=1e-12
        )
