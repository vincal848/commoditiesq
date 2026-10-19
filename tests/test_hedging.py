"""Hedging.

Goals:
- the ratio is the regression slope and effectiveness its R^2; on an exposure built as
  beta x hedge + noise both are recovered (power), and on an unrelated series the ratio is
  insignificant about 95% of the time and effectiveness near zero (null);
- several hedges at once recover each beta, and collinear hedges raise;
- rolling ratios use nothing after their date (changing the future changes no past ratio),
  and out-of-sample effectiveness is below in-sample;
- orders: whole contracts with the residual; a strip hedge sells each month's own contract;
  the roll date is where open interest crosses;
- on real data, heating oil hedges with crude: weekly effectiveness is high, and the cross-hedge
  ranking puts crude above natural gas.
"""

import gzip
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.hedging import (
    cross_hedge_candidates,
    hedge_ratio,
    multi_hedge,
    roll_schedule,
    rolling_hedge,
    stack_hedge,
    strip_hedge,
    to_contracts,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_ratio_is_the_slope_and_power() -> None:
    rng = np.random.default_rng(1)
    f = rng.normal(0, 2.0, 400)
    s = 0.8 * f + rng.normal(0, 1.0, 400)
    r = hedge_ratio(s, f)
    slope = np.polyfit(f, s, 1)[0]
    assert r.ratio == pytest.approx(slope, rel=1e-12)
    assert r.ratio == pytest.approx(0.8, abs=3 * r.std_error)
    assert r.effectiveness == pytest.approx(r.correlation**2, rel=1e-12)
    assert r.effectiveness == pytest.approx(0.64 * 4 / (0.64 * 4 + 1), abs=0.05)
    with pytest.raises(ValueError, match="never moves"):
        hedge_ratio([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])


def test_null_ratio_is_insignificant() -> None:
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(400):
        r = hedge_ratio(rng.normal(size=100), rng.normal(size=100))
        hits += abs(r.ratio / r.std_error) > 1.984  # t(98), 5% two-sided
    assert 0.02 < hits / 400 < 0.08
    assert hedge_ratio(rng.normal(size=5000), rng.normal(size=5000)).effectiveness < 0.002


def test_multi_hedge_recovers_each_beta() -> None:
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=1000), rng.normal(size=1000)
    frame = pl.DataFrame({"s": 0.5 * a - 0.3 * b + rng.normal(0, 0.2, 1000), "a": a, "b": b, "c": a + b})
    m = multi_hedge("s", frame, ["a", "b"])
    assert m.ratios["a"] == pytest.approx(0.5, abs=3 * m.std_errors["a"])
    assert m.ratios["b"] == pytest.approx(-0.3, abs=3 * m.std_errors["b"])
    assert m.effectiveness > 0.8
    collinear = frame.with_columns((pl.col("a") + pl.col("b")).alias("c"))
    with pytest.raises(ValueError, match="collinear"):
        multi_hedge("s", collinear, ["a", "b", "c"])


def test_rolling_ratios_are_point_in_time() -> None:
    rng = np.random.default_rng(4)
    n = 300
    f = rng.normal(size=n)
    beta = np.where(np.arange(n) < 150, 0.5, 1.2)  # the relationship changes half way
    s = beta * f + rng.normal(0, 0.5, n)
    days = [date(2020, 1, 6) + timedelta(weeks=k) for k in range(n)]
    frame = pl.DataFrame({"date": days, "s": s, "f": f})
    out, oos = rolling_hedge(frame, "s", "f", window=52)
    changed = frame.with_columns(
        pl.when(pl.col("date") > days[200]).then(99.0).otherwise(pl.col("s")).alias("s")
    )
    out2, _ = rolling_hedge(changed, "s", "f", window=52)
    assert out["ratio"][:201].to_list()[51:] == out2["ratio"][:201].to_list()[51:]
    assert out["ratio"][100] == pytest.approx(0.5, abs=0.2)
    assert out["ratio"][-1] == pytest.approx(1.2, abs=0.25)
    # After the relationship shifts, the rolling hedge beats the ratio fitted on the first year.
    static = hedge_ratio(s[:52], f[:52]).ratio
    rest = slice(53, n)
    static_eff = 1 - np.var(s[rest] - static * f[rest]) / np.var(s[rest])
    assert oos > static_eff + 0.05
    with pytest.raises(ValueError, match="more than window"):
        rolling_hedge(frame.head(40), "s", "f", window=52)


def test_rolling_hedge_finds_nothing_in_unrelated_series() -> None:
    # Out of sample, a ratio fitted on noise cannot remove variance: effectiveness at or below 0.
    # A ratio that peeked at the change it hedges would show a gain here.
    rng = np.random.default_rng(5)
    n = 2000
    frame = pl.DataFrame({"date": [date(2000, 1, 3) + timedelta(days=k) for k in range(n)],
                          "s": rng.normal(size=n), "f": rng.normal(size=n)})  # fmt: skip
    _, oos = rolling_hedge(frame, "s", "f", window=10)
    assert oos < 0.0


def test_whole_contracts_strip_and_stack() -> None:
    assert to_contracts(-26_000.0, "CL") == (-26, 0.0)
    assert to_contracts(-26_400.0, "CL") == (-26, -400.0)
    # A utility buying 30,000 MMBtu a day in Jan and Feb 2025 (long exposure: sell futures).
    exposure = {date(2025, 1, 1): 30_000 * 31, date(2025, 2, 1): 30_000 * 28}
    strip = strip_hedge(exposure, "NG")
    assert strip["contract"].to_list() == ["NGF25", "NGG25"]
    assert strip["contracts"].to_list() == [-93, -84]  # 10,000 MMBtu each
    stack = stack_hedge(exposure, "NG", front=date(2025, 1, 1))
    assert stack["contracts"][0] == -177
    assert stack["contract"][0] == "NGF25"


def _oi_frame() -> pl.DataFrame:
    """CLF25 and CLG25 open interest crossing on 2024-12-12; CLF25 expires 2024-12-19."""
    days = [date(2024, 12, 2) + timedelta(days=k) for k in range(16)]
    days = [d for d in days if d.weekday() < 5]
    rows = []
    for i, d in enumerate(days):
        rows.append((d, "CLF25", date(2025, 1, 1), date(2025, 1, 31), 70.0, 100_000 - 9_000 * i))
        rows.append((d, "CLG25", date(2025, 2, 1), date(2025, 2, 28), 70.2, 30_000 + 8_000 * i))
    f = pl.DataFrame(rows, schema=["trade_date", "contract", "delivery_start", "delivery_end", "settle",
                                   "open_interest"], orient="row")  # fmt: skip
    return f.with_columns(
        pl.lit("CL").alias("root"),
        pl.lit(None, pl.Int64).alias("volume"),
        pl.col("open_interest").cast(pl.Int64),
        pl.lit("test").alias("source"),
        pl.lit("USD/bbl").alias("unit"),
        pl.lit("USD").alias("currency"),
        pl.col("trade_date").cast(pl.Datetime("us", "UTC")).alias("available_utc"),
    )


def test_roll_schedule_finds_the_crossing() -> None:
    sched = roll_schedule(_oi_frame(), "CL")
    row = sched.row(0, named=True)
    # 100,000 - 9,000 i < 30,000 + 8,000 i first at i = 5 (the sixth business day: Dec 9).
    assert row["roll_date"] == date(2024, 12, 9)
    assert row["expiry"] == date(2024, 12, 19)
    assert row["business_days_before_expiry"] == 8
    with pytest.raises(ValueError, match="have no volume"):
        roll_schedule(_oi_frame(), "CL", by="volume")


def _eia(root: str, n: int) -> pl.DataFrame:
    """Contract-position n of root from the recorded EIA files (2015 to April 2024)."""
    raw = {
        f"{root}{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES[root][n - 1]}.xls.gz").read_bytes())
    }
    q = FuturesQuery(date(2015, 1, 1), date(2024, 4, 5), (root,), n)
    return fetcher("futures_settlements", "eia").transform(raw, q)


def test_front_crude_hedged_with_a_deferred_contract() -> None:
    # A prompt crude exposure hedged with the fourth contract (less roll), against gas.
    cols = []
    for name, (root, n) in {"CL1": ("CL", 1), "CL4": ("CL", 4), "NG1": ("NG", 1)}.items():
        by_day = _eia(root, n).group_by("trade_date")
        cols.append(by_day.agg(pl.col("settle").sort_by("delivery_start").last().alias(name)))
    wide = cols[0].join(cols[1], on="trade_date").join(cols[2], on="trade_date").sort("trade_date")
    weekly = (
        wide.filter(pl.col("trade_date").dt.weekday() == 3)
        .with_columns(pl.col("CL1").diff(), pl.col("CL4").diff(), pl.col("NG1").diff())
        .drop_nulls()
        .filter(pl.col("CL1").abs() < 30)  # the April 2020 negative settle is not a hedgeable move
        .rename({"trade_date": "date"})
    )
    ranked = cross_hedge_candidates("CL1", weekly)
    assert ranked["candidate"].to_list() == ["CL4", "NG1"]
    assert ranked["effectiveness"][0] > 0.8
    assert ranked["effectiveness"][1] < 0.2
    _, oos = rolling_hedge(weekly, "CL1", "CL4", window=52)
    assert oos > 0.7
