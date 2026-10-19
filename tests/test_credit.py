"""Counterparty exposure and CVA.

Goals:
- a forward's EE at t is a Black call with expiry t, and its PFE the lognormal quantile, to
  Monte Carlo error;
- a long option's EE grows at the rate: E[V_t] = V_0 e^{rt} (the revaluation on aged markets
  is consistent);
- netting a trade against its reverse leaves no exposure; trades that have paid drop out;
- collateral with a zero threshold cuts exposure to one grid step's move; an infinite one
  leaves it unchanged;
- CVA is the hand sum over the profile; effective EPE is at least EPE;
- swaps fix from the path: after a period's fixings, its value no longer moves with the curve.
"""

import math
from datetime import date, timedelta

import numpy as np
import pytest
from scipy.stats import norm

from commoditiesq.credit import Collateral, NettingSet, cva, grid, simulate_exposure
from commoditiesq.pricing import CommoditySwap, EuropeanOption, Market, swap_strip
from commoditiesq.pricing.engines import Black76, SwapValue
from commoditiesq.risk.var import Position

ASOF = date(2024, 4, 5)
T = date(2025, 4, 5)
F, K, VOL, RATE = 80.0, 80.0, 0.3, 0.04
MARKET = Market(asof=ASOF, rate=RATE, forwards={"CL": F}, vols={"CL": VOL})
DATES = grid(ASOF, T, 73)  # five steps of 73 days


def _forward(q: float = 1.0) -> Position:
    return Position(CommoditySwap("CL", K, (T,)), SwapValue(), q)


def _yf(d: date) -> float:
    return (d - ASOF).days / 365


def test_forward_ee_and_pfe_closed_form() -> None:
    p = simulate_exposure(NettingSet("cp", [_forward()]), MARKET, DATES, n_paths=20_000, seed=1)
    for k, d in enumerate(p.dates[1:], start=1):
        t, df = _yf(d), math.exp(-RATE * (_yf(T) - _yf(d)))
        s = VOL * math.sqrt(t)
        d1 = (math.log(F / K) + 0.5 * s * s) / s
        ee = df * (F * norm.cdf(d1) - K * norm.cdf(d1 - s))
        se = p.exposure[:, k].std() / math.sqrt(p.exposure.shape[0])
        assert p.ee[k] == pytest.approx(ee, abs=4 * se)
        pfe = df * max(F * math.exp(s * norm.ppf(0.95) - 0.5 * s * s) - K, 0.0)
        assert p.pfe[k] == pytest.approx(pfe, rel=0.03)
    assert p.ee[0] == pytest.approx(0.0, abs=1e-12)  # at the money today: no exposure yet


def test_long_option_ee_grows_at_the_rate() -> None:
    opt = Position(EuropeanOption("CL", 85.0, T, "call"), Black76(), 1.0)
    v0 = Black76().price(opt.product, MARKET)
    p = simulate_exposure(NettingSet("cp", [opt]), MARKET, DATES[:-1], n_paths=20_000, seed=2)
    for k, d in enumerate(p.dates):
        se = p.exposure[:, k].std() / math.sqrt(p.exposure.shape[0]) + 1e-9
        assert p.ee[k] == pytest.approx(v0 * math.exp(RATE * _yf(d)), abs=4 * se)


def test_netting_and_paid_trades() -> None:
    both = NettingSet("cp", [_forward(1.0), _forward(-1.0)])
    assert np.abs(simulate_exposure(both, MARKET, DATES, n_paths=200).values).max() < 1e-9
    after = [*DATES, T + timedelta(days=30)]
    p = simulate_exposure(NettingSet("cp", [_forward()]), MARKET, after, n_paths=200)
    assert (p.values[:, -1] == 0).all()
    itm = Position(EuropeanOption("CL", 10.0, T, "call"), Black76(), 1.0)  # deep in the money
    q = simulate_exposure(NettingSet("cp", [itm]), MARKET, after, n_paths=200)
    assert (q.values[:, -2] > 0).all()
    assert (q.values[:, -1] == 0).all()  # exercised and paid at expiry


def test_collateral_cuts_exposure() -> None:
    weekly = grid(ASOF, T, 14)  # two-week margin period of risk
    bare = simulate_exposure(NettingSet("cp", [_forward(1000.0)]), MARKET, weekly, n_paths=4000, seed=3)
    csa = NettingSet("cp", [_forward(1000.0)], Collateral(threshold=0.0))
    covered = simulate_exposure(csa, MARKET, weekly, n_paths=4000, seed=3)
    assert covered.ee[-1] < 0.25 * bare.ee[-1]
    # Posted on the previous grid date: exposure is the move over one margin period.
    prev = np.concatenate([np.zeros((4000, 1)), covered.values[:, :-1]], axis=1)
    assert np.allclose(covered.exposure, np.maximum(covered.values - np.maximum(prev, 0.0), 0.0))
    assert covered.ee[-1] > 0  # the gap risk a margin period leaves
    loose = NettingSet("cp", [_forward(1000.0)], Collateral(threshold=1e12))
    same = simulate_exposure(loose, MARKET, weekly, n_paths=4000, seed=3)
    assert np.allclose(same.exposure, bare.exposure)
    # A minimum transfer above every call means nothing is posted.
    lazy = NettingSet("cp", [_forward(1000.0)], Collateral(threshold=0.0, minimum_transfer=1e12))
    assert np.allclose(simulate_exposure(lazy, MARKET, weekly, n_paths=4000, seed=3).exposure, bare.exposure)


def test_cva_and_epe() -> None:
    p = simulate_exposure(NettingSet("cp", [_forward(1000.0)]), MARKET, DATES, n_paths=4000, seed=4)
    spread, lgd = 0.02, 0.6
    t = p.times
    s = np.exp(-spread / lgd * t)
    hand = lgd * sum(math.exp(-RATE * t[k]) * p.ee[k] * (s[k - 1] - s[k]) for k in range(1, len(t)))
    assert cva(p, spread, lgd, RATE) == pytest.approx(hand)
    assert p.effective_epe >= p.epe > 0
    with pytest.raises(ValueError, match="lgd"):
        cva(p, spread, 0.0)


def test_swap_fixes_from_the_path() -> None:
    june = swap_strip("CL", K, ((2024, 6),))[0]
    pos = Position(june, SwapValue(), 1.0)
    dates = [ASOF, date(2024, 6, 15), date(2024, 6, 28)]
    p = simulate_exposure(NettingSet("cp", [pos]), MARKET, dates, n_paths=4000, seed=5)
    # On 15 June the first ten fixings are set at the path's level L that day, and the rest are
    # forwards at L too: V = df (L - K), so V spreads like L, F sqrt(e^{s^2 t} - 1). Fixings left
    # at any constant would halve that.
    t = _yf(date(2024, 6, 15))
    df = math.exp(-RATE * (date(2024, 6, 28) - date(2024, 6, 15)).days / 365)
    expected = df * F * math.sqrt(math.exp(VOL**2 * t) - 1)
    assert p.values[:, 1].std() == pytest.approx(expected, rel=0.08)
    with pytest.raises(ValueError, match="past_fixings"):
        SwapValue().price(june, Market(asof=date(2024, 6, 10), rate=RATE, forwards={"CL": F}))
