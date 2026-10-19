"""Building blocks for signal research: term-structure measures, positioning, evaluation, and
signal returns without look-ahead.

Goals:
- on an exactly exponential curve F = F0 exp(-y tau), roll yield is y, constant-tenor log
  prices are exact, slope is -y and curvature 0; on real CL the roll yield's sign is the
  front-second spread's, and rolled returns add up to the continuous series;
- positioning z-scores match a hand computation and keep the release stamp;
- the IC finds a planted signal and not a random one, and decays with horizon; turnover is
  by hand;
- the probabilistic Sharpe ratio is calibrated (5% false positives on no-skill returns), the
  best of 20 no-skill strategies passes it most of the time, and the deflated Sharpe ratio
  brings that back to about 5% while still finding real skill;
- signal_returns applies the weight `lag` rows later, refuses lag 0, and vol scaling uses
  only past returns.
"""

import gzip
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq import evaluation as ev
from commoditiesq.backtest import signal_returns, summary, vol_scaled
from commoditiesq.core.schemas import SCHEMAS
from commoditiesq.curves import continuous_series, curve_shape, roll_yield, rolled_returns, tenor_curve
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.fundamentals import net_positioning

FIXTURES = Path(__file__).parent / "fixtures"


def _exp_curve(days: list[date], F0: float, y: float, months: int = 6) -> pl.DataFrame:
    """Monthly contracts priced exactly F0 exp(-y tau), tau to mid-delivery in years."""
    rows = []
    for d in days:
        for k in range(1, months + 1):
            m = (d.month - 1 + k) % 12 + 1
            yr = d.year + (d.month - 1 + k) // 12
            start = date(yr, m, 1)
            end = (start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
            tau = ((start + (end - start) / 2) - d).days / 365
            rows.append({"trade_date": d, "root": "CL", "contract": f"C{yr}{m:02d}", "delivery_start": start,
                         "delivery_end": end, "settle": F0 * math.exp(-y * tau), "volume": None,
                         "open_interest": None, "source": "test", "unit": "USD/bbl", "currency": "USD",
                         "available_utc": datetime(d.year, d.month, d.day, 22, tzinfo=UTC)})  # fmt: skip
    return pl.DataFrame(rows, schema=SCHEMAS["futures_settlements"])


def _cl(start: date, end: date) -> pl.DataFrame:
    raw = {
        f"CL{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES['CL'][n - 1]}.xls.gz").read_bytes())
        for n in (1, 2, 3, 4)
    }
    return fetcher("futures_settlements", "eia").transform(raw, FuturesQuery(start, end, ("CL",), 4))


# --- term structure ----------------------------------------------------------------------------


def test_measures_are_exact_on_an_exponential_curve() -> None:
    days = [date(2026, 1, 5), date(2026, 3, 18)]
    y = 0.12
    frame = _exp_curve(days, 70.0, y)
    ry = roll_yield(frame, "CL")
    assert ry["roll_yield"].to_list() == pytest.approx([y, y], abs=1e-12)
    assert roll_yield(frame, "CL", near=2, far=5)["roll_yield"].to_list() == pytest.approx([y, y], abs=1e-12)
    curve = tenor_curve(frame, "CL", (0.1, 0.25, 0.4, 2.0))
    assert curve["t0.25"].to_list() == pytest.approx([math.log(70.0) - y * 0.25] * 2, abs=1e-12)
    assert curve["t2"].to_list() == [None, None]  # beyond the six listed months
    assert curve["t0.1"][0] is None  # on 5 Jan the first contract (February) is 0.11 years out
    shape = curve_shape(frame, "CL", 0.15, 0.25, 0.35)
    assert shape["slope"].to_list() == pytest.approx([-y, -y], abs=1e-12)
    assert shape["curvature"].to_list() == pytest.approx([0.0, 0.0], abs=1e-12)
    assert ry["available_utc"].to_list() == [datetime(d.year, d.month, d.day, 22, tzinfo=UTC) for d in days]


def test_curvature_sees_a_convex_curve() -> None:
    frame = _exp_curve([date(2026, 1, 5)], 70.0, 0.0)
    tau = (
        pl.col("delivery_start")
        + (pl.col("delivery_end") - pl.col("delivery_start")) / 2
        - pl.col("trade_date")
    )
    frame = frame.with_columns((70.0 * (1 + 2.0 * (tau.dt.total_days() / 365 - 0.25) ** 2)).alias("settle"))
    assert curve_shape(frame, "CL", 0.15, 0.25, 0.35)["curvature"][0] > 0


def test_real_cl_roll_yield_and_rolled_returns() -> None:
    cl = _cl(date(2021, 1, 1), date(2023, 12, 31))
    ry = roll_yield(cl, "CL")
    spread = (
        cl.sort("trade_date", "delivery_start")
        .group_by("trade_date", maintain_order=True)
        .agg((pl.col("settle").first() - pl.col("settle").get(1)).alias("f1_minus_f2"))
    )
    both = ry.join(spread, on="trade_date").filter(pl.col("f1_minus_f2") != 0)
    assert (np.sign(both["roll_yield"].to_numpy()) == np.sign(both["f1_minus_f2"].to_numpy())).all()
    r = rolled_returns(cl, "CL", roll_offset=5)
    cont = continuous_series(cl, "CL", adjust="ratio", roll_offset=5)
    total = math.log(cont["adjusted"][-1] / cont["adjusted"][0])
    assert float(r["log_return"].sum()) == pytest.approx(total, abs=1e-10)
    assert r.height == cont.height - 1


def test_roll_yield_rejects_bad_positions() -> None:
    with pytest.raises(ValueError, match="near < far"):
        roll_yield(_exp_curve([date(2026, 1, 5)], 70.0, 0.1), "CL", near=2, far=2)


# --- positioning -------------------------------------------------------------------------------


def test_net_positioning_by_hand() -> None:
    n = 10
    days = [date(2025, 1, 7) + timedelta(weeks=i) for i in range(n)]
    longs = np.arange(n) * 1000 + 50_000
    shorts = np.full(n, 40_000)
    oi = np.full(n, 500_000)
    stamps = [
        datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=3, hours=20, minutes=30) for d in days
    ]
    cot = pl.DataFrame(
        {"report_date": days, "market_code": "067651", "market": "WTI", "category": "managed_money",
         "long": longs, "short": shorts, "spread": 0, "open_interest": oi, "source": "test",
         "unit": "contracts", "currency": None, "available_utc": stamps},
        schema=SCHEMAS["cot_positions"],
    )  # fmt: skip
    out = net_positioning(cot, "067651", window=4)
    share = (longs - shorts) / oi
    assert out["net"].to_list() == (longs - shorts).tolist()
    assert out["zscore"][3] == pytest.approx((share[3] - share[:4].mean()) / share[:4].std(ddof=1))
    assert out["zscore"][:3].to_list() == [None, None, None]
    assert out["available_utc"].to_list() == stamps  # the release, not the as-of Tuesday
    with pytest.raises(ValueError, match="no swap rows"):
        net_positioning(cot, "067651", category="swap")


# --- evaluation --------------------------------------------------------------------------------


def test_information_coefficient_finds_a_planted_signal() -> None:
    rng = np.random.default_rng(1)
    r = rng.standard_normal(2000)
    planted = r + 2.0 * rng.standard_normal(2000)  # knows the return, noisily
    assert 0.35 < ev.information_coefficient(planted, r) < 0.55
    assert abs(ev.information_coefficient(rng.standard_normal(2000), r)) < 0.06
    with_gaps = planted.copy()
    with_gaps[::7] = np.nan
    assert np.isfinite(ev.information_coefficient(with_gaps, r))


def test_ic_decays_with_horizon_and_respects_the_lag() -> None:
    rng = np.random.default_rng(2)
    T = 3000
    r = rng.standard_normal(T)
    signal = np.full(T, np.nan)
    signal[:-2] = r[2:] + rng.standard_normal(T - 2)  # predicts the return two rows ahead only
    decay = ev.ic_decay(signal, r, horizons=(1, 5, 20), lag=2)
    assert decay[1] > decay[5] > decay[20] > 0
    assert abs(ev.ic_decay(signal, r, horizons=(1,), lag=1)[1]) < 0.06  # wrong lag: nothing


def test_turnover_by_hand() -> None:
    w = np.array([[0.5, -0.5], [0.5, 0.5], [0.0, 0.5]])
    assert ev.turnover(w) == pytest.approx(((0 + 1.0) / 2 + (0.5 + 0) / 2) / 2)
    assert ev.turnover(np.ones(5)) == 0.0


def test_probabilistic_sharpe_is_calibrated() -> None:
    rng = np.random.default_rng(3)
    false = sum(ev.probabilistic_sharpe(rng.standard_normal(500)) > 0.95 for _ in range(1000))
    assert 0.03 < false / 1000 < 0.07
    sr = 0.1
    centered = [ev.probabilistic_sharpe(sr + rng.standard_normal(2000), benchmark=sr) for _ in range(400)]
    assert np.mean(centered) == pytest.approx(0.5, abs=0.04)


def test_deflated_sharpe_corrects_for_picking_the_best_of_many() -> None:
    """Twenty no-skill strategies, keep the best: the plain PSR calls it significant most of the
    time; the deflated Sharpe ratio is back near 5%. Real skill still clears it."""
    rng = np.random.default_rng(4)
    N, T, runs = 20, 500, 300
    psr_hits = dsr_hits = 0
    for _ in range(runs):
        trials = rng.standard_normal((N, T))
        best = trials[np.argmax(trials.mean(axis=1) / trials.std(axis=1, ddof=1))]
        psr_hits += ev.probabilistic_sharpe(best) > 0.95
        dsr_hits += ev.deflated_sharpe(best, n_trials=N) > 0.95
    assert psr_hits / runs > 0.5
    assert dsr_hits / runs < 0.10
    skilled = 0.15 + rng.standard_normal(2000)  # daily Sharpe 0.15 (2.4 a year), eight years of data
    assert ev.deflated_sharpe(skilled, n_trials=N) > 0.95
    sharpes = np.array([t.mean() / t.std(ddof=1) for t in rng.standard_normal((N, 2000))])
    assert ev.deflated_sharpe(skilled, n_trials=N, trial_sharpes=sharpes) > 0.95
    assert ev.deflated_sharpe(skilled, n_trials=1) == ev.probabilistic_sharpe(skilled)


# --- signal returns ----------------------------------------------------------------------------


def _wide(values: dict[str, list[float]], start: date = date(2026, 1, 1)) -> pl.DataFrame:
    n = len(next(iter(values.values())))
    return pl.DataFrame({"date": [start + timedelta(days=i) for i in range(n)], **values})


def test_signal_returns_applies_weights_lag_rows_later() -> None:
    w = _wide({"CL": [1.0, -1.0, 0.0, 1.0], "NG": [0.0, 2.0, 2.0, 2.0]})
    r = _wide({"CL": [0.01, 0.02, -0.03, 0.04], "NG": [0.1, -0.1, 0.05, 0.02]})
    out = signal_returns(w, r, lag=2)
    assert out["CL"].to_list() == pytest.approx([0.0, 0.0, 1.0 * -0.03, -1.0 * 0.04])
    assert out["NG"].to_list() == pytest.approx([0.0, 0.0, 0.0, 2.0 * 0.02])
    assert out["return"].to_list() == pytest.approx((out["CL"] + out["NG"]).to_list())
    assert signal_returns(w, r, lag=1)["CL"][1] == pytest.approx(1.0 * 0.02)
    with pytest.raises(ValueError, match="lag"):
        signal_returns(w, r, lag=0)
    with pytest.raises(ValueError, match="no returns"):
        signal_returns(w.with_columns(pl.lit(1.0).alias("HO")), r)


def test_vol_scaling_uses_only_past_returns() -> None:
    rng = np.random.default_rng(5)
    daily = 0.02
    r = _wide({"CL": list(daily * rng.standard_normal(300))})
    w = _wide({"CL": [1.0] * 300})
    scaled = vol_scaled(w, r, target=0.10, window=63)
    assert scaled["CL"][:62].to_list() == [None] * 62
    expected = 0.10 / (np.std(r["CL"].to_numpy()[:63], ddof=1) * math.sqrt(252))
    assert scaled["CL"][62] == pytest.approx(expected, rel=1e-12)
    # Changing a future return does not change today's weight.
    bumped = r.with_columns(
        pl.when(pl.int_range(pl.len()) == 200).then(1.0).otherwise(pl.col("CL")).alias("CL")
    )
    assert vol_scaled(w, bumped, 0.10, 63)["CL"][150] == scaled["CL"][150]


def test_summary_and_a_real_carry_run() -> None:
    """End to end on real CL: carry weights from roll yield, rolled returns, lag 2, deflated
    Sharpe over the variants tried (here three windows: count them all)."""
    cl = _cl(date(2015, 1, 1), date(2024, 4, 5))
    ry = roll_yield(cl, "CL").select(
        pl.col("trade_date").alias("date"), pl.col("roll_yield").sign().alias("CL")
    )
    rets = rolled_returns(cl, "CL").select(
        pl.col("trade_date").alias("date"), pl.col("log_return").alias("CL")
    )
    strat = signal_returns(ry, rets, lag=2)
    s = summary(strat)
    assert set(s) == {"annual_return", "annual_vol", "sharpe", "max_drawdown"}
    assert 0.1 < s["annual_vol"] < 1.0
    dsr = ev.deflated_sharpe(strat["return"].to_numpy(), n_trials=3)
    assert 0.0 <= dsr <= 1.0


def test_measures_are_known_only_when_every_input_is() -> None:
    """If the second contract's settle is published later than the front's, the roll yield is
    only known at the later time."""
    frame = _exp_curve([date(2026, 1, 5)], 70.0, 0.1)
    late = datetime(2026, 1, 6, 3, tzinfo=UTC)
    second = frame.sort("delivery_start")["contract"][1]
    frame = frame.with_columns(
        pl.when(pl.col("contract") == second)
        .then(pl.lit(late))
        .otherwise(pl.col("available_utc"))
        .alias("available_utc")
    )
    assert roll_yield(frame, "CL")["available_utc"][0] == late
    assert tenor_curve(frame, "CL", (0.25,))["available_utc"][0] == late
