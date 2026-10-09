"""Carbon: RGGI price-control schedules, a floored price model, California-Quebec auctions.

Goals:
- the RGGI reserve price and CCR/ECR trigger schedules equal the published figures, including the 2027
  redesign (ECR replaced by a $9 floor, two CCR tiers);
- the schedules agree with 73 auctions of history: no auction clears below its year's floor, the floor
  binds exactly in 2010-2012, and every auction that released CCR allowances cleared at or above the
  trigger (three exactly at it);
- the model recovers known drift and volatility, never simulates below the floor, and ignores floored
  observations when fitting;
- out of sample (one auction ahead, 2014 on) its 80% intervals cover about 80%, and its point forecast
  is compared with the random walk;
- California-Quebec auction results parse from CARB's summary PDF;
- a simulated carbon price feeds the clean spark spread path by path.
"""

from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.core.units import spark_spread
from commoditiesq.data.datasets import AuctionQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.evaluation import diebold_mariano, interval_coverage, mae
from commoditiesq.instruments.carbon import RGGI
from commoditiesq.models.carbon import FlooredRandomWalk, trigger_probability

FIXTURES = Path(__file__).parent / "fixtures"


@cache
def _rggi() -> pl.DataFrame:
    import gzip

    raw = {"page": gzip.decompress((FIXTURES / "rggi_prices_volumes.html.gz").read_bytes())}
    query = AuctionQuery(date(2008, 1, 1), date(2026, 12, 31))
    out = fetcher("allowance_auctions", "rggi").transform(raw, query)
    return out.filter(pl.col("offering") == "current").sort("auction")


def test_rggi_schedules_match_published_values() -> None:
    reserve = {2010: 1.86, 2011: 1.89, 2012: 1.93, 2013: 1.98, 2014: 2.00, 2019: 2.26, 2021: 2.38,
               2025: 2.62, 2026: 2.69, 2027: 9.00, 2028: 9.63}  # fmt: skip
    for year, price in reserve.items():
        assert RGGI.reserve_price(year) == price, year
    ccr = {2014: 4.00, 2015: 6.00, 2021: 13.00, 2022: 13.91, 2023: 14.88, 2024: 15.92, 2025: 17.03,
           2026: 18.22, 2027: 19.50}  # fmt: skip
    for year, price in ccr.items():
        assert RGGI.ccr_trigger(year) == price, year
    tier2 = [RGGI.ccr_trigger(y, tier=2) for y in range(2027, 2032)]
    assert tier2 == [29.25, 31.30, 33.49, 35.83, 38.34]  # New York's rule text
    assert RGGI.ecr_trigger(2021) == 6.00
    assert RGGI.ecr_trigger(2022) == 6.42
    assert RGGI.ecr_trigger(2026) == 8.41  # Auction 73 notice
    assert RGGI.ecr_trigger(2020) is None
    assert RGGI.ecr_trigger(2027) is None  # replaced by the higher floor
    assert RGGI.ccr_trigger(2013) is None
    assert RGGI.ccr_trigger(2026, tier=2) is None
    with pytest.raises(ValueError, match="2037"):
        RGGI.reserve_price(2038)


def test_schedules_agree_with_auction_history() -> None:
    df = _rggi()
    floors = np.array([RGGI.reserve_price(d.year) for d in df["date"]])
    prices = df["clearing_price"].to_numpy()
    assert df.height == 73
    assert (prices >= floors - 1e-9).all()
    at_floor = df.filter(pl.Series(np.isclose(prices, floors)))["auction"].to_list()
    assert at_floor == [9, 10, 11, 12, 13, 14, 15, 16, 17, 18]  # Sept 2010 - Dec 2012
    released = df.filter(pl.col("ccr_sold") > 0)
    triggers = np.array([RGGI.ccr_trigger(d.year) for d in released["date"]])
    cleared = released["clearing_price"].to_numpy()
    assert released.height == 8
    assert (cleared >= triggers - 1e-9).all()
    assert released.filter(pl.Series(np.isclose(cleared, triggers)))["auction"].to_list() == [23, 54, 62]


def test_fit_recovers_drift_and_volatility() -> None:
    rng = np.random.default_rng(0)
    steps = 0.02 + 0.1 * rng.standard_normal(4000)
    prices = 5.0 * np.exp(np.cumsum(steps))
    fit = FlooredRandomWalk.fit(prices, floors=np.zeros_like(prices))
    returns = steps[1:]  # prices start after the first step
    assert fit.n_obs == returns.size
    assert fit.mu == pytest.approx(returns.mean(), abs=1e-10)
    assert fit.sigma == pytest.approx(returns.std(ddof=1), abs=1e-10)


def test_fit_ignores_floored_observations() -> None:
    """Prices pinned at the floor say nothing about volatility; including them would shrink sigma."""
    prices = np.array([3.0, 2.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.4, 2.9])
    floors = np.full(prices.size, 2.0)
    fit = FlooredRandomWalk.fit(prices, floors)
    kept = np.diff(np.log(prices))[[0, 7]]  # 3.0 -> 2.5 and 2.4 -> 2.9: neither end at the floor
    assert fit.n_obs == 2
    assert fit.mu == pytest.approx(kept.mean())
    assert fit.sigma == pytest.approx(kept.std(ddof=1))


def test_simulation_respects_each_years_floor() -> None:
    model = FlooredRandomWalk(mu=-0.3, sigma=0.4, n_obs=50)
    floors = np.array([RGGI.reserve_price(y) for y in (2026, 2026, 2027, 2027, 2028)])
    paths = model.simulate(3.0, floors, n_paths=20_000, rng=np.random.default_rng(1))
    assert paths.shape == (20_000, 5)
    assert (paths >= floors).all()
    assert (paths[:, 2:4] >= 9.0).all()  # the 2027 floor lifts every path
    assert np.isclose(paths[:, 1], 2.69).mean() > 0.2  # strong negative drift: mass at the floor
    unfloored = FlooredRandomWalk(mu=0.01, sigma=0.1, n_obs=50).simulate(
        20.0, np.zeros(1), 400_000, np.random.default_rng(2)
    )
    assert np.log(unfloored[:, 0] / 20.0).mean() == pytest.approx(0.01, abs=1e-3)


def test_trigger_probability() -> None:
    paths = np.array([[10.0, 20.0], [10.0, 12.0], [19.0, 12.0], [5.0, 5.0]])
    years = [2026, 2026]
    assert trigger_probability(paths, [RGGI.ccr_trigger(y) for y in years]) == pytest.approx(0.5)


def _walk_forward() -> tuple[np.ndarray, ...]:
    df = _rggi()
    prices = df["clearing_price"].to_numpy()
    floors = np.array([RGGI.reserve_price(d.year) for d in df["date"]])
    first = int(np.argmax(df["date"].dt.year().to_numpy() >= 2014))
    actual, median, rw, lo, hi = [], [], [], [], []
    for k in range(first, df.height):
        model = FlooredRandomWalk.fit(prices[:k], floors[:k])
        paths = model.simulate(prices[k - 1], floors[k : k + 1], 20_000, np.random.default_rng(k))[:, 0]
        actual.append(prices[k])
        median.append(np.median(paths))
        lo.append(np.quantile(paths, 0.1))
        hi.append(np.quantile(paths, 0.9))
        rw.append(prices[k - 1])
    return tuple(np.array(x) for x in (actual, median, rw, lo, hi))


def test_out_of_sample_intervals_are_calibrated() -> None:
    actual, _, _, lo, hi = _walk_forward()
    assert actual.size == 51
    rate, _, p = interval_coverage(actual, lo, hi, level=0.8)
    assert 0.65 < rate < 0.95
    assert p > 0.05


def test_point_forecast_against_the_random_walk() -> None:
    """A negative result, kept on purpose: the drift is real (prices rose from $3 to $38) but too small
    against auction-to-auction noise to beat 'same as last auction' significantly."""
    actual, median, rw, _, _ = _walk_forward()
    _, p = diebold_mariano(actual - median, actual - rw, loss="absolute")
    assert mae(actual, median) == pytest.approx(mae(actual, rw), rel=0.15)
    assert p > 0.05


def _carb() -> pl.DataFrame:
    raw = {"summary": (FIXTURES / "carb_results_summary.pdf").read_bytes()}
    query = AuctionQuery(date(2012, 1, 1), date(2026, 12, 31))
    out = fetcher("allowance_auctions", "carb").transform(raw, query)
    return validate(out, "allowance_auctions")


def _row(df: pl.DataFrame, program: str, auction: int, offering: str) -> dict[str, object]:
    sel = df.filter(
        (pl.col("program") == program) & (pl.col("auction") == auction) & (pl.col("offering") == offering)
    )
    assert sel.height == 1
    return sel.row(0, named=True)


def test_carb_summary_parses_every_auction() -> None:
    pytest.importorskip("pypdf")
    df = _carb()
    assert df.filter(pl.col("program") == "CA-QC").height == 2 * 48
    assert df.filter(pl.col("program") == "CA").height == 2 * 8
    latest = _row(df, "CA-QC", 48, "current")
    assert latest["date"] == date(2026, 8, 1)  # the summary gives the auction month only
    assert latest["quantity_offered"] == 49_016_180
    assert latest["quantity_sold"] == 49_016_180
    assert latest["clearing_price"] == 32.48
    assert latest["unit"] == "USD/metric ton CO2e"
    assert latest["available_utc"] == datetime(2026, 9, 1, tzinfo=UTC)
    assert _row(df, "CA-QC", 48, "future_vintage")["clearing_price"] == 32.75
    # Stray characters in the PDF text between the name and the numbers.
    feb26 = _row(df, "CA-QC", 46, "current")
    assert (feb26["quantity_offered"], feb26["clearing_price"]) == (54_975_757, 27.94)
    assert _row(df, "CA-QC", 46, "future_vintage")["quantity_sold"] == 6_263_000
    # A price wrapped onto its own line.
    assert _row(df, "CA-QC", 18, "current")["clearing_price"] == 15.73
    assert _row(df, "CA-QC", 29, "future_vintage")["clearing_price"] == 34.01
    may20 = _row(df, "CA-QC", 23, "current")  # the COVID auction: most allowances unsold
    assert may20["quantity_offered"] == 57_540_731
    assert may20["quantity_sold"] == 21_161_000
    assert may20["clearing_price"] == 16.68
    first = _row(df, "CA", 1, "current")
    assert (first["date"], first["clearing_price"]) == (date(2012, 11, 1), 10.09)
    assert _row(df, "CA", 1, "future_vintage")["quantity_offered"] == 39_450_000


def test_carbon_paths_feed_the_clean_spark_spread() -> None:
    carbon = FlooredRandomWalk(mu=0.03, sigma=0.15, n_obs=50).simulate(
        20.0, np.full(4, RGGI.reserve_price(2027)), 10_000, np.random.default_rng(3)
    )
    margin = np.asarray(spark_spread(30.0, 3.0, 7.0, vom=3.0, carbon=carbon, emission_rate=0.37))
    assert margin.shape == carbon.shape
    assert margin[0, 0] == pytest.approx(30.0 - 21.0 - 3.0 - 0.37 * carbon[0, 0])
    assert 0 < (margin < 0).mean() < 1  # some paths' carbon cost erases the margin
