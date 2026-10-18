"""Pricing: immutable products priced by swappable engines (QuantLib's split).

Goals:
- Black-76 matches Hull's worked example, put-call parity holds exactly,
  analytic Greeks match finite differences, implied vol round-trips;
- Margrabe is exact for exchange options and equals Kirk at zero strike;
  Kirk (an approximation) stays within 1% of Monte Carlo for a spark spread
  and collapses to Black-76 when the short leg vanishes;
- Turnbull-Wakeman APO is exact with one fixing, within 1% of Monte Carlo
  for a monthly average, and handles fixings already set;
- Monte Carlo under Schwartz-Smith prices an option on a futures contract
  at Black-76 with the model's exact futures volatility (futures are
  lognormal in that model);
- engines reject products they cannot price; generic bump Greeks agree
  with analytic ones.
"""

import math
from datetime import date, timedelta

import numpy as np
import pytest

from commoditiesq.curves import ForwardCurve
from commoditiesq.models import LuciaSchwartz, SchwartzSmith
from commoditiesq.pricing import (
    AveragePriceOption,
    EuropeanOption,
    Market,
    SpreadOption,
    greeks,
)
from commoditiesq.pricing.engines import Black76, Kirk, Margrabe, MonteCarlo, TurnbullWakeman

ASOF = date(2026, 1, 2)


def _in(days: int) -> date:
    return ASOF + timedelta(days=days)


def _market(**overrides: object) -> Market:
    base: dict[str, object] = {
        "asof": ASOF,
        "rate": 0.04,
        "forwards": {"CL": 70.0, "PJM": 60.0, "HH": 3.5},
        "vols": {"CL": 0.35, "PJM": 0.5, "HH": 0.4},
        "correlations": {("PJM", "HH"): 0.6},
    }
    return Market(**{**base, **overrides})  # type: ignore[arg-type]


# --- Black-76 ------------------------------------------------------------------------------------


def test_black76_hull_example() -> None:
    """Hull, Options Futures and Other Derivatives: European put on a futures,
    F = K = 20, r = 9%, sigma = 25%, 4 months: 1.12."""
    m = Market(asof=ASOF, rate=0.09, forwards={"X": 20.0}, vols={"X": 0.25})
    put = EuropeanOption("X", strike=20.0, expiry=ASOF + timedelta(days=round(365 * 4 / 12)), kind="put")
    assert Black76().price(put, m) == pytest.approx(1.12, abs=0.005)


@pytest.mark.parametrize("strike", [50.0, 70.0, 95.0])
def test_put_call_parity(strike: float) -> None:
    m, expiry = _market(), _in(180)
    call = Black76().price(EuropeanOption("CL", strike, expiry, "call"), m)
    put = Black76().price(EuropeanOption("CL", strike, expiry, "put"), m)
    T = 180 / 365
    assert call - put == pytest.approx(math.exp(-0.04 * T) * (70.0 - strike), abs=1e-12)


def test_black76_limits() -> None:
    m = _market()
    expired = EuropeanOption("CL", 60.0, ASOF, "call")
    assert Black76().price(expired, m) == pytest.approx(10.0)
    zero_vol = _market(vols={"CL": 0.0})
    T = 90 / 365
    assert Black76().price(EuropeanOption("CL", 60.0, _in(90), "call"), zero_vol) == pytest.approx(
        math.exp(-0.04 * T) * 10.0
    )
    assert Black76().price(EuropeanOption("CL", 80.0, _in(90), "call"), zero_vol) == 0.0


def test_analytic_greeks_match_bumps() -> None:
    m, opt = _market(), EuropeanOption("CL", 72.0, _in(120), "call")
    analytic = Black76().greeks(opt, m)
    bumped = greeks(Black76(), opt, m)
    for name in ("delta", "gamma", "vega"):
        assert analytic[name] == pytest.approx(bumped[name], rel=1e-4), name
    assert 0 < analytic["delta"] < 1
    assert analytic["gamma"] > 0
    assert analytic["vega"] > 0


@pytest.mark.parametrize(("strike", "kind"), [(50.0, "put"), (70.0, "call"), (90.0, "call")])
def test_implied_vol_round_trip(strike: float, kind: str) -> None:
    m, opt = _market(), EuropeanOption("CL", strike, _in(200), kind)  # type: ignore[arg-type]
    price = Black76().price(opt, m)
    assert Black76().implied_vol(opt, m, price) == pytest.approx(0.35, abs=1e-8)


def test_implied_vol_rejects_impossible_prices() -> None:
    m, opt = _market(), EuropeanOption("CL", 60.0, _in(200), "call")
    with pytest.raises(ValueError, match="no implied vol"):
        Black76().implied_vol(opt, m, 5.0)  # below discounted intrinsic (~9.8)


def test_monte_carlo_matches_black76() -> None:
    m, opt = _market(), EuropeanOption("CL", 75.0, _in(250), "call")
    mc = MonteCarlo(n_paths=400_000, seed=1)
    price, se = mc.price_with_error(opt, m)
    assert abs(price - Black76().price(opt, m)) < 4 * se


# --- spreads -------------------------------------------------------------------------------------


def test_margrabe_parity_and_kirk_at_zero_strike() -> None:
    m, expiry = _market(), _in(180)
    long_short = SpreadOption("PJM", "HH", ratio=7.5, strike=0.0, expiry=expiry)
    short_long = SpreadOption("HH", "PJM", ratio=1 / 7.5, strike=0.0, expiry=expiry)
    a = Margrabe().price(long_short, m)
    b = Margrabe().price(short_long, m)
    T = 180 / 365
    # max(X - Y, 0) - max(Y - X, 0) = X - Y; the second payoff is scaled by 1/7.5.
    assert a - 7.5 * b == pytest.approx(math.exp(-0.04 * T) * (60.0 - 7.5 * 3.5), abs=1e-10)
    assert Kirk().price(long_short, m) == pytest.approx(a, rel=1e-12)
    with pytest.raises(ValueError, match="zero strike"):
        Margrabe().price(SpreadOption("PJM", "HH", 7.5, 5.0, expiry), m)


def test_kirk_spark_spread_within_one_percent_of_monte_carlo() -> None:
    m = _market()
    spark = SpreadOption("PJM", "HH", ratio=7.5, strike=5.0, expiry=_in(180))  # heat rate 7.5, VOM $5
    kirk = Kirk().price(spark, m)
    mc, se = MonteCarlo(n_paths=400_000, seed=3).price_with_error(spark, m)
    assert abs(kirk - mc) < max(4 * se, 0.01 * mc)


def test_kirk_reduces_to_black76_without_short_leg() -> None:
    m = _market(forwards={"PJM": 60.0, "HH": 1e-12})
    expiry = _in(180)
    kirk = Kirk().price(SpreadOption("PJM", "HH", ratio=1.0, strike=55.0, expiry=expiry), m)
    black = Black76().price(EuropeanOption("PJM", 55.0, expiry, "call"), m)
    assert kirk == pytest.approx(black, rel=1e-8)


# --- average price options -----------------------------------------------------------------------


def _fixings(start_days: int, n: int) -> tuple[date, ...]:
    return tuple(_in(start_days + i) for i in range(n))


def test_apo_with_one_fixing_is_black76() -> None:
    m = _market()
    apo = AveragePriceOption("CL", strike=72.0, fixings=(_in(90),))
    euro = EuropeanOption("CL", 72.0, _in(90), "call")
    assert TurnbullWakeman().price(apo, m) == pytest.approx(Black76().price(euro, m), rel=1e-12)


def test_monthly_apo_within_one_percent_of_monte_carlo() -> None:
    m = _market()
    apo = AveragePriceOption("CL", strike=70.0, fixings=_fixings(60, 22))
    tw = TurnbullWakeman().price(apo, m)
    mc, se = MonteCarlo(n_paths=200_000, seed=5).price_with_error(apo, m)
    assert abs(tw - mc) < max(4 * se, 0.01 * mc)
    # Averaging lowers volatility: cheaper than the option on the last fixing alone.
    assert tw < Black76().price(EuropeanOption("CL", 70.0, apo.fixings[-1], "call"), m)


def test_seasoned_apo() -> None:
    m = _market()
    # Half the fixings already set at 80: the option is deep in the money.
    past = (80.0,) * 11
    fixings = tuple(_in(-11 + i) for i in range(22))
    apo = AveragePriceOption("CL", strike=70.0, fixings=fixings, past_fixings=past)
    tw = TurnbullWakeman().price(apo, m)
    mc, se = MonteCarlo(n_paths=200_000, seed=8).price_with_error(apo, m)
    assert abs(tw - mc) < max(4 * se, 0.01 * mc)
    # Every fixing set: discounted intrinsic.
    done = AveragePriceOption("CL", 70.0, tuple(_in(-22 + i) for i in range(22)), past_fixings=(80.0,) * 22)
    assert TurnbullWakeman().price(done, m) == pytest.approx(10.0)
    with pytest.raises(ValueError, match="past_fixings"):
        AveragePriceOption("CL", 70.0, fixings, past_fixings=(80.0,) * 3).check(ASOF)


# --- model-based Monte Carlo ---------------------------------------------------------------------


def test_schwartz_smith_option_on_futures_is_black76_with_model_vol() -> None:
    ss = SchwartzSmith(kappa=1.5, sigma_chi=0.3, sigma_xi=0.15, rho=0.3, mu_xi=0.0, lam_chi=0.0, lam_xi=0.0)
    x0 = np.array([0.05, math.log(70.0)])
    t, T = 0.5, 0.75  # option expires at t on a futures contract expiring at T
    option_expiry, futures_expiry = _in(round(365 * t)), _in(round(365 * T))
    t, T = round(365 * t) / 365, round(365 * T) / 365
    k, sc, sx, r = ss.kappa, ss.sigma_chi, ss.sigma_xi, ss.rho
    var = (
        sc**2 * math.exp(-2 * k * (T - t)) * (1 - math.exp(-2 * k * t)) / (2 * k)
        + sx**2 * t
        + 2 * r * sc * sx * math.exp(-k * (T - t)) * (1 - math.exp(-k * t)) / k
    )
    F0 = float(ss.forward(x0, T))
    m = Market(asof=ASOF, rate=0.03, forwards={"CL": F0}, vols={"CL": math.sqrt(var / t)})
    opt = EuropeanOption("CL", 72.0, option_expiry, "call", futures_expiry=futures_expiry)
    black = Black76().price(opt, m)
    mc, se = MonteCarlo(n_paths=400_000, seed=11, model=ss, x0=x0).price_with_error(opt, m)
    assert abs(mc - black) < 4 * se


def test_lucia_schwartz_futures_price_is_a_martingale() -> None:
    """Under Q the futures price is a martingale: E[F(t, T)] = F(0, T).

    The seasonal term belongs to the delivery date T, so it must enter at
    phase0 + T. Evaluating it at phase0 + (T - t) shifts the cycle by the
    option's life, so the simulated futures price is biased.
    """
    ls = LuciaSchwartz(
        kappa=1.5, sigma_chi=0.3, sigma_xi=0.15, rho=0.3, mu_xi=0.0, a1=0.3, b1=0.2, phase0=0.1
    )
    x0 = np.array([0.05, math.log(3.0)])
    option_expiry, futures_expiry = _in(182), _in(274)
    T = 274 / 365
    F0 = float(ls.forward(x0, T))
    m = Market(asof=ASOF, rate=0.03, forwards={"NG": F0}, vols={"NG": 0.3})
    mc = MonteCarlo(n_paths=200_000, seed=5, model=ls, x0=x0)
    call = EuropeanOption("NG", F0, option_expiry, "call", futures_expiry=futures_expiry)
    put = EuropeanOption("NG", F0, option_expiry, "put", futures_expiry=futures_expiry)
    # Same seed, so call - put = df * (F_t - K) path by path: its mean is df * (E[F_t] - F0).
    (c, se_c), (p, se_p) = mc.price_with_error(call, m), mc.price_with_error(put, m)
    assert abs(c - p) < 4 * (se_c + se_p)


# --- API -----------------------------------------------------------------------------------------


def test_engines_reject_products_they_cannot_price() -> None:
    m = _market()
    with pytest.raises(TypeError, match="Black76 cannot price SpreadOption"):
        Black76().price(SpreadOption("PJM", "HH", 7.5, 0.0, _in(30)), m)
    with pytest.raises(TypeError, match="Kirk cannot price"):
        Kirk().price(EuropeanOption("CL", 70.0, _in(30), "call"), m)


def test_market_lookups() -> None:
    m = _market()
    assert m.corr("HH", "PJM") == m.corr("PJM", "HH") == 0.6
    assert m.corr("CL", "CL") == 1.0
    with pytest.raises(KeyError, match="no correlation"):
        m.corr("CL", "HH")
    with pytest.raises(KeyError, match="no forward"):
        m.forward("BRENT")
    assert m.bumped(forward=("CL", 1.0)).forward("CL") == 71.0
    assert m.forward("CL") == 70.0  # bumping returns a new market


def test_products_validate() -> None:
    with pytest.raises(ValueError, match="kind"):
        EuropeanOption("CL", 70.0, _in(30), "straddle")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fixings"):
        AveragePriceOption("CL", 70.0, fixings=())
    with pytest.raises(ValueError, match="ratio"):
        SpreadOption("PJM", "HH", ratio=-1.0, strike=0.0, expiry=_in(30))


# --- bump Greeks with forward curves -------------------------------------------------------------


def _flat_curve(price: float) -> ForwardCurve:
    starts = [date(2026, m, 1) for m in range(1, 13)]
    ends = [date(2026, m + 1, 1) - timedelta(days=1) for m in range(1, 12)] + [date(2026, 12, 31)]
    return ForwardCurve(
        ASOF,
        tuple(f"M{m}" for m in range(1, 13)),
        np.array(starts, dtype="datetime64[D]"),
        np.array(ends, dtype="datetime64[D]"),
        np.full(12, price),
        "USD/unit",
    )


def test_bump_greeks_see_forward_curves() -> None:
    """Engines that read curves (Kirk, Turnbull-Wakeman) must feel the forward bump.

    A flat curve at the flat forward is the same market, so it must give the
    same Greeks as the market with no curve (it used to give delta 0).
    """
    flat = _market()
    with_curves = _market(curves={"PJM": _flat_curve(60.0), "HH": _flat_curve(3.5)})
    spark = SpreadOption("PJM", "HH", ratio=7.5, strike=5.0, expiry=_in(180))
    a, b = greeks(Kirk(), spark, flat), greeks(Kirk(), spark, with_curves)
    for key in ("delta_PJM", "delta_HH", "gamma_PJM", "vega_PJM"):
        assert b[key] == pytest.approx(a[key], rel=1e-6), key
    assert b["delta_PJM"] > 0 > b["delta_HH"]

    fixings = tuple(_in(d) for d in range(150, 180, 3))
    apo = AveragePriceOption("PJM", 62.0, fixings)
    a, b = greeks(TurnbullWakeman(), apo, flat), greeks(TurnbullWakeman(), apo, with_curves)
    assert b["delta"] == pytest.approx(a["delta"], rel=1e-6)
    assert 0 < b["delta"] < 1


def test_bump_greeks_with_only_a_curve() -> None:
    m = Market(asof=ASOF, rate=0.04, curves={"PJM": _flat_curve(60.0)}, vols={"PJM": 0.5})
    apo = AveragePriceOption("PJM", 62.0, tuple(_in(d) for d in range(150, 180, 3)))
    ref = _market()
    assert greeks(TurnbullWakeman(), apo, m)["delta"] == pytest.approx(
        greeks(TurnbullWakeman(), apo, ref)["delta"], rel=1e-6
    )


def test_black76_greeks_at_expiry_and_zero_vol() -> None:
    """Greeks of an expired or zero-vol option are those of the intrinsic payoff
    (they used to raise ZeroDivisionError)."""
    expired = _market(asof=_in(90))
    call = EuropeanOption("CL", 60.0, _in(90), "call")
    put = EuropeanOption("CL", 60.0, _in(90), "put")
    assert Black76().greeks(call, expired) == {"delta": 1.0, "gamma": 0.0, "vega": 0.0}
    assert Black76().greeks(put, expired)["delta"] == 0.0
    flat = Black76().greeks(EuropeanOption("CL", 80.0, _in(90), "call"), _market(vols={"CL": 0.0}))
    assert flat == {"delta": 0.0, "gamma": 0.0, "vega": 0.0}
