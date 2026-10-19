"""Term-structure vol: Samuelson decay, delivery-month seasons, calendar spread options.

Goals:
- the closed-form covariance equals numerical integration of the instantaneous vols, and an
  expiry after delivery raises;
- Samuelson: an option on a near contract has a higher Black vol than on a far one, the far
  vol tends to sigma_inf, and the terminal correlation is below the instantaneous one (equal
  when the vol is flat in time to delivery);
- the fit returns "nothing here" on signal-free data: flat vol gives sigma_0 = sigma_inf and no
  season; it recovers a known Samuelson curve, season and correlation decay from simulated
  settlements (a power test);
- TermVol.market wires vols and terminal correlations so that Margrabe prices a calendar
  spread exactly as the closed form, and engines asked for a vol at any expiry get the model's;
- on real NG settlements the fitted vol rises toward delivery.
"""

import gzip
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from commoditiesq.curves import ForwardCurve
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.pricing import EuropeanOption, Market, TermVol, calendar_spread, contract_vols
from commoditiesq.pricing.engines import Black76, Margrabe

FIXTURES = Path(__file__).parent / "fixtures"
ASOF = date(2024, 1, 2)
YEAR = 365.0


def _t(d: date, asof: date = ASOF) -> float:
    return (d - asof).days / YEAR


def test_covariance_is_the_integral_of_the_instantaneous_vols() -> None:
    m = TermVol(0.8, 0.3, 2.0, {1: 1.2, 11: 0.9}, beta=0.5)
    d1, d2, T = date(2024, 11, 1), date(2025, 1, 1), date(2024, 10, 20)
    rho = math.exp(-0.5 * (_t(d2) - _t(d1)))

    def f(s: float) -> float:
        return m.instantaneous(_t(d1) - s, d1) * m.instantaneous(_t(d2) - s, d2) * rho

    assert m.covariance(ASOF, T, d1, d2) == pytest.approx(quad(f, 0, _t(T))[0], rel=1e-10)
    # kappa = 0: a constant vol of sigma_0.
    assert TermVol(0.8, 0.3, 0.0).black_vol(ASOF, T, d1) == pytest.approx(0.8)
    with pytest.raises(ValueError, match="after a delivery start"):
        m.covariance(ASOF, date(2024, 11, 2), d1, d2)


def test_samuelson_term_structure_and_terminal_correlation() -> None:
    m = TermVol(0.9, 0.3, 3.0, beta=0.3)
    expiry = date(2024, 3, 1)
    vols = contract_vols(m, ASOF, expiry, [date(2024, 4, 1), date(2024, 10, 1), date(2027, 1, 1)])
    assert vols[0] > vols[1] > vols[2]
    assert vols[2] == pytest.approx(0.3, abs=0.005)
    d1, d2 = date(2024, 4, 1), date(2025, 4, 1)  # a year apart: the near leg's vol rises alone
    inst = math.exp(-0.3 * (_t(d2) - _t(d1)))
    assert m.correlation(ASOF, expiry, d1, d2) < inst - 1e-3  # small: the far vol barely moves
    flat = TermVol(0.4, 0.4, 3.0, beta=0.3)
    assert flat.correlation(ASOF, expiry, d1, d2) == pytest.approx(inst, rel=1e-12)


def _simulate(model: TermVol, start: date, days: int, seed: int) -> pl.DataFrame:
    """Daily settles of monthly contracts listed 18 months ahead, with returns drawn from the
    model's instantaneous covariance (business days, weekends spanning three days)."""
    rng = np.random.default_rng(seed)
    first = date(start.year, start.month, 1)
    deliveries = [date(first.year + (first.month - 1 + k) // 12, (first.month - 1 + k) % 12 + 1, 1)
                  for k in range(days // 21 + 24)]  # fmt: skip
    log_price = {d: math.log(3.0) for d in deliveries}
    rows = []
    day, prev = start, None
    for _ in range(days):
        while day.weekday() >= 5:
            day += timedelta(days=1)
        live = [d for d in deliveries if day < d <= day + timedelta(days=548)]
        if prev is not None:
            dt = (day - prev).days / YEAR
            cov = np.array([[model.instantaneous(_t(a, day), a) * model.instantaneous(_t(b, day), b)
                             * math.exp(-model.beta * abs(_t(b, day) - _t(a, day))) for b in live]
                            for a in live]) * dt  # fmt: skip
            shocks = rng.multivariate_normal(np.zeros(len(live)), cov)
            for d, z in zip(live, shocks, strict=True):
                log_price[d] += z
        for d in live:
            end = date(d.year + d.month // 12, d.month % 12 + 1, 1) - timedelta(days=1)
            rows.append((day, "NG", f"NG{d:%Y%m}", d, end, math.exp(log_price[d])))
        prev, day = day, day + timedelta(days=1)
    frame = pl.DataFrame(
        rows,
        schema=["trade_date", "root", "contract", "delivery_start", "delivery_end", "settle"],
        orient="row",
    )
    return frame.with_columns(
        pl.lit(None, pl.Int64).alias("volume"),
        pl.lit(None, pl.Int64).alias("open_interest"),
        pl.lit("sim").alias("source"),
        pl.lit("USD/MMBtu").alias("unit"),
        pl.lit("USD").alias("currency"),
        pl.col("trade_date").cast(pl.Datetime("us", "UTC")).alias("available_utc"),
    )


def test_fit_finds_nothing_in_flat_vol() -> None:
    sim = _simulate(TermVol(0.35, 0.35, 2.0, beta=0.2), date(2020, 1, 6), 750, seed=1)
    fit = TermVol.fit(sim, "NG", seasonal=True)
    assert fit.sigma_0 == pytest.approx(0.35, abs=0.03)
    assert fit.sigma_inf == pytest.approx(0.35, abs=0.03)
    assert max(abs(v - 1) for v in fit.season.values()) < 0.08
    assert fit.beta == pytest.approx(0.2, abs=0.08)


def test_fit_recovers_samuelson_season_and_beta() -> None:
    winter = {12: 1.3, 1: 1.3, 2: 1.3}
    truth = TermVol(0.9, 0.3, 3.0, winter, beta=0.8)
    sim = _simulate(truth, date(2020, 1, 6), 750, seed=2)
    fit = TermVol.fit(sim, "NG", seasonal=True)
    # The season is normalized to a mean of 1: compare winter with summer, and the vols per
    # unit of the summer multiplier.
    summer = np.mean([fit.season[m] for m in (5, 6, 7, 8)])
    assert np.mean([fit.season[m] for m in winter]) / summer == pytest.approx(1.3, abs=0.08)
    assert fit.sigma_0 * summer == pytest.approx(0.9, abs=0.12)
    assert fit.sigma_inf * summer == pytest.approx(0.3, abs=0.03)
    assert fit.kappa == pytest.approx(3.0, abs=1.2)
    assert fit.beta == pytest.approx(0.8, abs=0.15)


def _market() -> tuple[Market, ForwardCurve]:
    starts = [date(2024, m, 1) for m in (3, 4, 5, 6)]
    ends = [date(2024, m + 1, 1) - timedelta(days=1) for m in (3, 4, 5, 6)]
    labels = ("NGH24", "NGJ24", "NGK24", "NGM24")
    prices = [2.6, 2.5, 2.55, 2.7]
    curve = ForwardCurve(ASOF, labels, np.array(starts, dtype="datetime64[D]"),
                         np.array(ends, dtype="datetime64[D]"), np.array(prices), "USD/MMBtu")  # fmt: skip
    forwards = {"NG": prices[0], **dict(zip(labels, prices, strict=True))}
    return Market(asof=ASOF, rate=0.05, forwards=forwards, curves={"NG": curve}), curve


def test_market_prices_calendar_spreads_with_terminal_correlation() -> None:
    model = TermVol(0.9, 0.3, 3.0, beta=0.5)
    base, _ = _market()
    expiry = date(2024, 2, 26)
    m = model.market(base, "NG", expiry=expiry)
    d1, d2 = date(2024, 3, 1), date(2024, 4, 1)
    # Margrabe on NGH24 - NGJ24 equals the closed form with the model's integrated variances.
    T = _t(expiry)
    v1, v2 = model.covariance(ASOF, expiry, d1, d1), model.covariance(ASOF, expiry, d2, d2)
    c = model.covariance(ASOF, expiry, d1, d2)
    s = math.sqrt((v1 + v2 - 2 * c) / T)
    F1, F2 = 2.6, 2.5
    dd1 = (math.log(F1 / F2) + 0.5 * s * s * T) / (s * math.sqrt(T))
    hand = math.exp(-0.05 * T) * (F1 * norm.cdf(dd1) - F2 * norm.cdf(dd1 - s * math.sqrt(T)))
    got = Margrabe().price(calendar_spread("NGH24", "NGJ24", 0.0, expiry), m)
    assert got == pytest.approx(hand, rel=1e-10)
    assert m.corr("NG", "NGJ24") == m.corr("NGH24", "NGJ24")
    assert m.vol("NG", expiry=expiry) == m.vol("NGH24", expiry=expiry)  # the root is its front
    # A European option at an expiry between slices reads the model's Black vol.
    mid = date(2024, 1, 20)
    assert m.vol("NGK24", expiry=mid) == pytest.approx(model.black_vol(ASOF, mid, date(2024, 5, 1)), abs=2e-3)
    opt = EuropeanOption("NGK24", 2.6, mid, "call")
    assert Black76().price(opt, m) > 0
    with pytest.raises(KeyError, match="no curve"):
        model.market(base, "CL")


def test_real_ng_vol_rises_toward_delivery() -> None:
    raw = {f"NG{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES['NG'][n - 1]}.xls.gz").read_bytes())
           for n in range(1, 5)}  # fmt: skip
    settles = fetcher("futures_settlements", "eia").transform(
        raw, FuturesQuery(date(2015, 1, 1), date(2024, 4, 5), ("NG",), 4)
    )
    fit = TermVol.fit(settles, "NG")
    assert fit.sigma_0 > fit.sigma_inf
    assert 0.2 < fit.sigma_inf < 1.0
    assert 0.0 < fit.beta < 3.0
