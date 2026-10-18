"""Maximum-smoothness forward curve (discrete form of Benth, Koekebakker & Ollmar 2007).

Goals:
- daily values whose average over every contract's delivery period equals the
  contract price exactly;
- smoother than the flat step curve (lower curvature energy);
- equal prices give a constant curve; a seasonal prior that already fits the
  prices is returned unchanged;
- ForwardCurve.at(..., method="smooth") exposes it; gaps between periods are
  rejected rather than invented.
"""

from datetime import date, timedelta

import numpy as np
import pytest

from commoditiesq.curves import ForwardCurve, smooth_daily

ASOF = date(2026, 1, 2)


def _monthly(prices: list[float], first: tuple[int, int] = (2026, 2)) -> ForwardCurve:
    y, m = first
    starts, ends = [], []
    for _ in prices:
        start = date(y, m, 1)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        starts.append(start)
        ends.append(date(y, m, 1) - timedelta(days=1))
    return ForwardCurve(
        ASOF,
        tuple(f"P{i}" for i in range(len(prices))),
        np.array(starts, dtype="datetime64[D]"),
        np.array(ends, dtype="datetime64[D]"),
        np.array(prices, dtype=np.float64),
        "USD/MMBtu",
    )


NG = _monthly([3.1, 3.0, 2.8, 2.7, 2.75, 2.9, 3.0, 3.1, 3.3, 3.8, 4.4, 4.6, 4.2])


def test_every_contract_average_is_preserved() -> None:
    days, values = smooth_daily(NG)
    for start, end, price in zip(NG.delivery_start, NG.delivery_end, NG.price, strict=True):
        inside = (days >= start) & (days <= end)
        assert values[inside].mean() == pytest.approx(price, abs=1e-10)
    assert days[0] == NG.delivery_start[0]
    assert days[-1] == NG.delivery_end[-1]


def test_smoother_than_the_step_curve() -> None:
    days, values = smooth_daily(NG)
    step = NG.at(days, "flat")
    assert np.sum(np.diff(values, 2) ** 2) < 0.1 * np.sum(np.diff(step, 2) ** 2)


def test_equal_prices_give_a_constant_curve() -> None:
    _, values = smooth_daily(_monthly([3.0] * 6))
    assert np.allclose(values, 3.0, atol=1e-10)


def test_a_consistent_prior_is_kept() -> None:
    """The step curve already averages to every price, so as a prior it needs no correction;
    without the prior the answer is the (different) smooth curve."""
    days, smooth = smooth_daily(NG)
    step = NG.at(days, "flat")
    _, with_prior = smooth_daily(NG, prior=step)
    assert np.allclose(with_prior, step, atol=1e-9)
    assert not np.allclose(smooth, step, atol=1e-3)


def test_at_method_smooth() -> None:
    days, values = smooth_daily(NG)
    pick = [10, 100, 300]
    assert np.allclose(NG.at(days[pick], "smooth"), values[pick], atol=1e-12)
    assert np.isnan(NG.at(date(2025, 1, 1), "smooth")[0])  # before the curve


def test_gaps_are_rejected() -> None:
    gappy = ForwardCurve(
        ASOF,
        ("a", "b"),
        np.array(["2026-02-01", "2026-04-01"], dtype="datetime64[D]"),
        np.array(["2026-02-28", "2026-04-30"], dtype="datetime64[D]"),
        np.array([3.0, 3.2]),
        "x",
    )
    with pytest.raises(ValueError, match="gap"):
        smooth_daily(gappy)


def test_a_linear_trend_is_reproduced_exactly() -> None:
    """With equal-length periods and prices rising linearly, a straight line meets every
    average with zero curvature, so the maximum-smoothness curve is that line."""
    starts = [np.datetime64("2026-02-01") + np.timedelta64(30 * i, "D") for i in range(5)]
    curve = ForwardCurve(
        ASOF,
        tuple("abcde"),
        np.array(starts),
        np.array([s + np.timedelta64(29, "D") for s in starts]),
        np.array([3.0, 3.3, 3.6, 3.9, 4.2]),
        "x",
    )
    _, values = smooth_daily(curve)
    assert np.allclose(np.diff(values, 2), 0.0, atol=1e-10)
    assert values[-1] - values[0] == pytest.approx(0.3 / 30 * 149)


def test_a_single_contract_is_flat_or_the_shifted_prior() -> None:
    """One average cannot pin a slope that second differences do not penalize: the KKT
    system is singular (it used to return whatever the solver made of that)."""
    curve = _monthly([3.2])
    days, values = smooth_daily(curve)
    assert np.allclose(values, 3.2, rtol=0, atol=1e-12)
    prior = np.linspace(-0.5, 0.5, days.size) ** 2
    _, shaped = smooth_daily(curve, prior)
    assert shaped.mean() == pytest.approx(3.2, abs=1e-12)
    assert np.allclose(shaped - prior, shaped[0] - prior[0], rtol=0, atol=1e-12)
