"""Discount curves bootstrapped from Treasury constant-maturity yields.

Goals:
- bills discount at (1 + y/2)^(-2T); every input note or bond reprices to par from the curve;
- a flat par curve gives a flat zero curve at the semiannual-equivalent rate;
- a flat DiscountCurve prices exactly like the scalar rate in every engine family (Black-76,
  American, LSMC); a sloped curve changes long-dated values and not short-dated ones;
- Barone-Adesi-Whaley uses the zero rate to expiry.
"""

import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from commoditiesq.curves import DiscountCurve
from commoditiesq.pricing import AmericanOption, EuropeanOption, Market
from commoditiesq.pricing.engines import LSMC, BaroneAdesiWhaley, Binomial, Black76

ASOF = date(2026, 1, 2)
YIELDS = {"cmt_1m": 0.0430, "cmt_3m": 0.0425, "cmt_6m": 0.0415, "cmt_1y": 0.0400, "cmt_2y": 0.0380,
          "cmt_5y": 0.0390, "cmt_10y": 0.0420, "cmt_30y": 0.0460}  # fmt: skip


def _par_price(curve: DiscountCurve, years: float, coupon: float) -> float:
    n = round(2 * years)
    return sum(coupon / 2 * curve.discount(i / 2) for i in range(1, n + 1)) + curve.discount(n / 2)


def test_bills_and_par_bonds_reprice() -> None:
    c = DiscountCurve.from_treasury(ASOF, YIELDS)
    for name, years in (("cmt_3m", 0.25), ("cmt_6m", 0.5), ("cmt_1y", 1.0)):
        assert c.discount(years) == pytest.approx((1 + YIELDS[name] / 2) ** (-2 * years), rel=1e-12)
    for name, years in (("cmt_2y", 2), ("cmt_5y", 5), ("cmt_10y", 10), ("cmt_30y", 30)):
        assert _par_price(c, years, YIELDS[name]) == pytest.approx(1.0, abs=1e-12)


def test_flat_par_curve_is_a_flat_zero_curve() -> None:
    y = 0.05
    c = DiscountCurve.from_treasury(ASOF, {k: y for k in YIELDS})
    assert np.allclose(c.zero_rates, 2 * math.log1p(y / 2), rtol=0, atol=1e-12)
    assert c.forward_rate(3.0, 7.0) == pytest.approx(2 * math.log1p(y / 2), abs=1e-12)


def test_flat_curve_prices_like_the_rate() -> None:
    r = 0.045
    flat = Market(asof=ASOF, rate=r, forwards={"CL": 70.0}, vols={"CL": 0.35})
    curved = Market(asof=ASOF, rate=0.0, forwards={"CL": 70.0}, vols={"CL": 0.35},
                    discount_curve=DiscountCurve.flat(ASOF, r))  # fmt: skip
    eu = EuropeanOption("CL", 72.0, ASOF + timedelta(days=200), "put")
    am = AmericanOption("CL", 72.0, ASOF + timedelta(days=200), "put")
    for engine, product in ((Black76(), eu), (Binomial(500), am), (BaroneAdesiWhaley(), am)):
        assert engine.price(product, curved) == pytest.approx(engine.price(product, flat), rel=1e-12)


def test_storage_discounts_on_the_curve() -> None:
    from test_lsmc import MARKET, STORAGE

    engine = LSMC(kappa=5.0, sigma=0.5, n_paths=500, levels=26, seed=2)
    r = MARKET.rate
    flat = replace(MARKET, rate=0.0, discount_curve=DiscountCurve.flat(MARKET.asof, r))
    assert engine.intrinsic(STORAGE, flat) == pytest.approx(engine.intrinsic(STORAGE, MARKET), rel=1e-12)
    assert engine.price(STORAGE, flat) == pytest.approx(engine.price(STORAGE, MARKET), rel=1e-12)
    # Rates rising through the year make later cash worth less than at a flat rate.
    steep = DiscountCurve(MARKET.asof, np.array([0.1, 2.0]), np.array([r, r + 0.06]))
    rising = replace(flat, discount_curve=steep)
    assert engine.intrinsic(STORAGE, rising) < engine.intrinsic(STORAGE, MARKET)


def test_slope_moves_long_values_not_short_ones() -> None:
    up = DiscountCurve(ASOF, np.array([0.25, 5.0]), np.array([0.04, 0.10]))
    flat = DiscountCurve.flat(ASOF, 0.04)
    short = EuropeanOption("CL", 70.0, ASOF + timedelta(days=30), "call")
    long = EuropeanOption("CL", 70.0, ASOF + timedelta(days=4 * 365), "call")

    def px(opt: EuropeanOption, c: DiscountCurve) -> float:
        return Black76().price(
            opt, Market(asof=ASOF, rate=0.0, forwards={"CL": 70.0}, vols={"CL": 0.3}, discount_curve=c)
        )

    assert px(short, up) == pytest.approx(px(short, flat), rel=1e-12)  # flat below 3 months
    assert px(long, up) < px(long, flat) * 0.85


def test_baw_uses_the_zero_rate_to_expiry() -> None:
    c = DiscountCurve(ASOF, np.array([0.25, 2.0]), np.array([0.02, 0.08]))
    opt = AmericanOption("CL", 75.0, ASOF + timedelta(days=365), "put")
    curved = Market(asof=ASOF, rate=0.0, forwards={"CL": 70.0}, vols={"CL": 0.35}, discount_curve=c)
    flat = Market(asof=ASOF, rate=c.zero(1.0), forwards={"CL": 70.0}, vols={"CL": 0.35})
    assert BaroneAdesiWhaley().price(opt, curved) == pytest.approx(
        BaroneAdesiWhaley().price(opt, flat), rel=1e-12
    )


def test_validation() -> None:
    with pytest.raises(ValueError, match="increasing"):
        DiscountCurve(ASOF, np.array([1.0, 0.5]), np.array([0.04, 0.04]))
    with pytest.raises(ValueError, match="unknown tenors"):
        DiscountCurve.from_treasury(ASOF, {"cmt_4y": 0.04})
    with pytest.raises(ValueError, match="no yields"):
        DiscountCurve.from_treasury(ASOF, {})
