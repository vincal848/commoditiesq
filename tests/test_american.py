"""American options on futures.

Goals:
- with a zero rate there is no reason to exercise early: both engines give Black-76;
- the binomial tree with European exercise converges to Black-76;
- American >= European, and a deep in-the-money put at a high rate is worth its intrinsic value
  (exercise now and earn interest on it);
- American put-call symmetry for futures (cost of carry 0): C(F, K) = P(K, F) (McDonald &
  Schroder 1998), a check independent of either engine's construction;
- Barone-Adesi-Whaley stays within 0.4% of a fine tree up to six months (its known bias grows
  with maturity);
- the smile is read at the strike, cq.price defaults to the tree.
"""

from datetime import date, timedelta

import pytest

import commoditiesq as cq
from commoditiesq.pricing import AmericanOption, EuropeanOption, Market, flat_surface
from commoditiesq.pricing.engines import BaroneAdesiWhaley, Binomial, Black76

ASOF = date(2026, 1, 2)
BAW, TREE = BaroneAdesiWhaley(), Binomial(4000)


def _m(F: float = 70.0, r: float = 0.05, vol: float = 0.35) -> Market:
    return Market(asof=ASOF, rate=r, forwards={"CL": F}, vols={"CL": vol})


def _in(days: int) -> date:
    return ASOF + timedelta(days=days)


@pytest.mark.parametrize(("K", "kind"), [(60.0, "put"), (70.0, "call"), (85.0, "put"), (85.0, "call")])
def test_zero_rate_is_european(K: float, kind: str) -> None:
    m = _m(r=0.0)
    eu = Black76().price(EuropeanOption("CL", K, _in(365), kind), m)  # type: ignore[arg-type]
    am = AmericanOption("CL", K, _in(365), kind)  # type: ignore[arg-type]
    assert BAW.price(am, m) == pytest.approx(eu, rel=1e-12)
    assert TREE.price(am, m) == pytest.approx(eu, abs=2e-3)


def test_tree_converges_to_black76_for_european_exercise() -> None:
    m = _m()
    for K, kind in ((60.0, "put"), (70.0, "call"), (90.0, "call")):
        opt = EuropeanOption("CL", K, _in(200), kind)  # type: ignore[arg-type]
        assert TREE.price(opt, m) == pytest.approx(Black76().price(opt, m), abs=2e-3)


def test_early_exercise_premium_and_immediate_exercise() -> None:
    m = _m(r=0.08)
    for K, kind in ((60.0, "put"), (75.0, "put"), (65.0, "call")):
        eu = Black76().price(EuropeanOption("CL", K, _in(365), kind), m)  # type: ignore[arg-type]
        am = AmericanOption("CL", K, _in(365), kind)  # type: ignore[arg-type]
        assert BAW.price(am, m) > eu
        assert TREE.price(am, m) > eu
    deep = _m(F=40.0, r=0.10)
    put = AmericanOption("CL", 100.0, _in(365), "put")
    assert Black76().price(EuropeanOption("CL", 100.0, _in(365), "put"), deep) < 60.0  # discounted
    assert TREE.price(put, deep) == pytest.approx(60.0, abs=1e-9)
    assert BAW.price(put, deep) == pytest.approx(60.0, abs=1e-9)


def test_put_call_symmetry() -> None:
    call = TREE.price(AmericanOption("CL", 80.0, _in(270), "call"), _m(F=70.0, r=0.06))
    put = TREE.price(AmericanOption("CL", 70.0, _in(270), "put"), _m(F=80.0, r=0.06))
    assert call == pytest.approx(put, rel=2e-4)


@pytest.mark.parametrize("days", [30, 91, 182])
@pytest.mark.parametrize(("K", "kind"), [(60.0, "put"), (70.0, "put"), (70.0, "call"), (80.0, "call")])
def test_baw_is_close_to_the_tree_for_listed_maturities(days: int, K: float, kind: str) -> None:
    m, opt = _m(), AmericanOption("CL", K, _in(days), kind)  # type: ignore[arg-type]
    assert BAW.price(opt, m) == pytest.approx(Binomial(8000).price(opt, m), rel=4e-3)


def test_smile_expiry_and_default_engine() -> None:
    opt = AmericanOption("CL", 60.0, _in(120), "put")
    surface = Market(
        asof=ASOF,
        rate=0.05,
        forwards={"CL": 70.0},
        surfaces={"CL": flat_surface(ASOF, 0.42, (_in(60), _in(180)))},
    )
    assert TREE.price(opt, surface) == pytest.approx(TREE.price(opt, _m(vol=0.42)), rel=1e-9)
    assert BAW.price(opt, surface) == pytest.approx(BAW.price(opt, _m(vol=0.42)), rel=1e-12)
    expired = Market(asof=_in(120), rate=0.05, forwards={"CL": 50.0}, vols={"CL": 0.35})
    assert TREE.price(opt, expired) == BAW.price(opt, expired) == 10.0
    still = _m(F=50.0, vol=0.0)  # zero vol: exercise now (10), not wait for a discounted 10
    assert TREE.price(opt, still) == 10.0
    assert TREE.price(EuropeanOption("CL", 60.0, _in(120), "put"), still) < 10.0
    assert cq.price(opt, _m()) == Binomial().price(opt, _m())
    assert cq.greeks(opt, _m())["delta"] < 0
    with pytest.raises(ValueError, match="strike"):
        AmericanOption("CL", 0.0, _in(10))


def test_tree_greeks_are_smooth() -> None:
    """A plain CRR tree's price is piecewise linear in the forward, so a bumped gamma came out
    near zero (0.0001 against 0.038). With the Black-76 last step, bump Greeks from a coarse tree
    agree with Black-76's analytic ones for European exercise and with BAW's for American."""
    from commoditiesq.pricing import greeks

    m = _m()
    eu = EuropeanOption("CL", 64.0, _in(40), "put")
    analytic = Black76().greeks(eu, m)
    tree = greeks(Binomial(500), eu, m)
    for key in ("delta", "gamma", "vega"):
        assert tree[key] == pytest.approx(analytic[key], rel=0.01), key
    am = AmericanOption("CL", 64.0, _in(40), "put")
    assert greeks(Binomial(500), am, m)["gamma"] == pytest.approx(greeks(BAW, am, m)["gamma"], rel=0.02)
