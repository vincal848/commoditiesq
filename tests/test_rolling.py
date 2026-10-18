"""Continuous futures series and ForwardCurve roll/spread/arrow utilities.

Goals:
- continuous_series follows the nearest contract, rolling on the expiry
  calendar (optionally k business days early);
- ratio back-adjustment makes every daily return a same-contract return;
  difference back-adjustment makes every daily change a same-contract change;
  the latest segment is never adjusted;
- ForwardCurve.spread, .roll and .to_arrow behave as documented.
"""

import gzip
from datetime import date
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.curves import ForwardCurve, continuous_series
from commoditiesq.curves.rolling import Adjust
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.models import contract_returns

FIXTURES = Path(__file__).parent / "fixtures"


def _cl(start: date, end: date) -> pl.DataFrame:
    raw = {
        f"CL{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES['CL'][n - 1]}.xls.gz").read_bytes())
        for n in (1, 2)
    }
    return fetcher("futures_settlements", "eia").transform(raw, FuturesQuery(start, end, ("CL",), 2))


FRAME = _cl(date(2021, 1, 1), date(2023, 12, 31))  # avoids the negative 2020 settle


def test_ratio_adjusted_returns_are_same_contract_returns() -> None:
    cont = continuous_series(FRAME, "CL", adjust="ratio")
    adj_returns = np.diff(np.log(cont["adjusted"].to_numpy()))
    dates, same = contract_returns(FRAME, "CL")
    assert cont["trade_date"].to_list()[1:] == dates.tolist()
    assert np.allclose(adj_returns, same[:, 0], rtol=0, atol=1e-12)


def test_difference_adjusted_changes_are_same_contract_changes() -> None:
    cont = continuous_series(FRAME, "CL", adjust="difference")
    settle = {(r["trade_date"], r["contract"]): r["settle"] for r in FRAME.iter_rows(named=True)}
    rows = cont.rows(named=True)
    for prev, cur in pairwise(rows):
        expected = cur["settle"] - settle[(prev["trade_date"], cur["contract"])]
        assert cur["adjusted"] - prev["adjusted"] == pytest.approx(expected, abs=1e-9)


def test_latest_segment_is_unadjusted_and_raw_has_jumps() -> None:
    methods: tuple[Adjust, ...] = ("ratio", "difference")
    for method in methods:
        cont = continuous_series(FRAME, "CL", adjust=method)
        last = cont.filter(pl.col("contract") == cont["contract"][-1])
        assert np.allclose(last["adjusted"], last["settle"])
    raw = continuous_series(FRAME, "CL", adjust="none")
    assert np.array_equal(raw["adjusted"].to_numpy(), raw["settle"].to_numpy())
    assert raw["contract"].n_unique() > 30  # it rolls monthly


def test_early_roll() -> None:
    # CLN23 expires Tue 20 Jun 2023 (19 Jun was Juneteenth). Rolling 2 business days early,
    # the last day on CLN23 is Thu 15 Jun and Fri 16 Jun is already CLQ23.
    cont = continuous_series(FRAME, "CL", adjust="none", roll_offset=2)
    held = dict(zip(cont["trade_date"], cont["contract"], strict=True))
    assert held[date(2023, 6, 15)] == "CLN23"
    assert held[date(2023, 6, 16)] == "CLQ23"
    on_expiry = continuous_series(FRAME, "CL", adjust="none")
    assert (
        dict(zip(on_expiry["trade_date"], on_expiry["contract"], strict=True))[date(2023, 6, 20)] == "CLN23"
    )


def _curve(asof: date, prices: list[float], labels: str = "abc") -> ForwardCurve:
    starts = np.array(["2026-02-01", "2026-03-01", "2026-04-01"], dtype="datetime64[D]")
    ends = np.array(["2026-02-28", "2026-03-31", "2026-04-30"], dtype="datetime64[D]")
    return ForwardCurve(asof, tuple(labels), starts, ends, np.array(prices), "USD/bbl")


def test_forward_curve_spread_and_roll() -> None:
    a, b = _curve(date(2026, 1, 2), [70.0, 71.0, 72.0]), _curve(date(2026, 1, 2), [68.0, 70.5, 73.0])
    s = a.spread(b)
    assert s.price.tolist() == [2.0, 0.5, -1.0]
    assert s.labels == a.labels
    rolled = a.roll(date(2026, 3, 15))
    assert rolled.asof == date(2026, 3, 15)
    assert rolled.labels == ("b", "c")  # February fully delivered
    # Another commodity over the same delivery months combines by period, not label.
    other = a.spread(_curve(date(2026, 1, 2), [1.0, 2.0, 3.0], labels="xyz"), ratio=2.0)
    assert other.price.tolist() == [68.0, 67.0, 66.0]
    assert other.labels == ("a-x", "b-y", "c-z")


def test_forward_curve_spread_matches_periods_and_checks_units() -> None:
    from dataclasses import replace

    a = _curve(date(2026, 1, 2), [70.0, 71.0, 72.0])
    later = replace(a, labels=("b2", "c2"), delivery_start=a.delivery_start[1:],
                    delivery_end=a.delivery_end[1:], price=np.array([1.0, 2.0]))  # fmt: skip
    s = a.spread(later)
    assert s.price.tolist() == [70.0, 70.0]  # only the two months both curves quote
    assert s.delivery_start.tolist() == a.delivery_start[1:].tolist()
    with pytest.raises(ValueError, match="units"):
        a.spread(replace(a, unit="USD/gal"))
    with pytest.raises(ValueError, match="different dates"):
        a.spread(replace(a, asof=date(2026, 1, 5)))


def test_to_arrow() -> None:
    pytest.importorskip("pyarrow")
    table = _curve(date(2026, 1, 2), [70.0, 71.0, 72.0]).to_arrow()
    assert table.num_rows == 3
    assert table.column("price").to_pylist() == [70.0, 71.0, 72.0]


def test_ratio_adjustment_refuses_a_non_positive_roll_price() -> None:
    """Rolling one day early in April 2020 rolls out of CLK20 on 20 April, when it
    settled at -37.63. A ratio through that price would flip the sign of all earlier
    history; it must raise, and the difference adjustment still works."""
    year = _cl(date(2020, 1, 1), date(2020, 12, 31))
    with pytest.raises(ValueError, match="positive prices"):
        continuous_series(year, "CL", adjust="ratio", roll_offset=1)
    cont = continuous_series(year, "CL", adjust="difference", roll_offset=1)
    assert cont.filter(pl.col("trade_date") == date(2020, 4, 20))["settle"][0] < 0
    # Rolling at expiry (21 April, CLK20 at 10.01) is fine: the negative day keeps its sign.
    at_expiry = continuous_series(year, "CL", adjust="ratio")
    assert at_expiry.filter(pl.col("trade_date") == date(2020, 4, 20))["adjusted"][0] < 0
    assert (at_expiry.filter(pl.col("settle") > 0)["adjusted"] > 0).all()
