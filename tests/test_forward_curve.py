from datetime import UTC, date, datetime

import numpy as np
import polars as pl
import pytest

from commoditiesq.core.schemas import SCHEMAS
from commoditiesq.curves import ForwardCurve
from commoditiesq.instruments import CL, ISOS, PEAK_5X16

ASOF = date(2026, 10, 8)


def _curve() -> ForwardCurve:
    contracts = CL.active(ASOF, 3)  # Nov26, Dec26, Jan27
    # Passed out of order on purpose: Jan27=72, Dec26=71, Nov26=70.
    return ForwardCurve.from_contracts(ASOF, contracts[::-1], [72.0, 71.0, 70.0], "USD/bbl")


def test_from_contracts_sorts_by_delivery() -> None:
    c = _curve()
    assert c.labels == ("CLX26", "CLZ26", "CLF27")
    assert c.price.tolist() == [70.0, 71.0, 72.0]


def test_curve_is_immutable() -> None:
    c = _curve()
    with pytest.raises(ValueError, match="read-only"):
        c.price[0] = 0.0


def test_flat_returns_the_period_price_and_nan_outside() -> None:
    c = _curve()
    got = c.at(
        [date(2026, 11, 1), date(2026, 11, 30), date(2026, 12, 1), date(2027, 1, 31), date(2027, 2, 1)]
    )
    assert got[:4].tolist() == [70.0, 70.0, 71.0, 72.0]
    assert np.isnan(got[4])


def test_flat_is_nan_in_gaps() -> None:
    c = ForwardCurve(
        ASOF,
        ("a", "b"),
        np.array(["2026-11-01", "2027-01-01"], dtype="datetime64[D]"),
        np.array(["2026-11-30", "2027-01-31"], dtype="datetime64[D]"),
        np.array([1.0, 2.0]),
        "x",
    )
    assert np.isnan(c.at(date(2026, 12, 15))[0])


def test_linear_hits_midpoints_and_stays_between() -> None:
    c = _curve()
    # 31-day months: the midpoint is exactly the 16th.
    assert c.at([date(2026, 12, 16), date(2027, 1, 16)], "linear").tolist() == [71.0, 72.0]
    between = c.at([date(2026, 12, 20), date(2026, 12, 31), date(2027, 1, 5)], "linear")
    assert np.all(np.diff(between) > 0)
    assert np.all((between > 71) & (between < 72))


def test_overlapping_periods_rejected() -> None:
    with pytest.raises(ValueError, match="non-overlapping"):
        ForwardCurve(
            ASOF,
            ("a", "b"),
            np.array(["2026-11-01", "2026-11-15"], dtype="datetime64[D]"),
            np.array(["2026-11-30", "2026-12-15"], dtype="datetime64[D]"),
            np.array([1.0, 2.0]),
            "x",
        )


def test_hourly_shaping_preserves_each_period_average() -> None:
    nyiso = ISOS["NYISO"]
    rng = np.random.default_rng(3)
    profile = rng.uniform(0.5, 1.5, (7, 24))
    peak = ForwardCurve(
        ASOF,
        ("Nov26 peak", "Jan27 peak"),
        np.array(["2026-11-01", "2027-01-01"], dtype="datetime64[D]"),
        np.array(["2026-11-30", "2027-01-31"], dtype="datetime64[D]"),
        np.array([55.0, 80.0]),
        "USD/MWh",
    )
    hourly = peak.to_hourly(nyiso.tz, block=PEAK_5X16, profile=profile)
    means = hourly.group_by("label").agg(pl.col("price").mean(), pl.len()).sort("label")
    assert np.allclose(means["price"].to_numpy(), [80.0, 55.0])  # sorted by label: Jan27, Nov26
    # Nov 2026: 21 weekdays minus Thanksgiving = 20 peak days; Jan 2027: 21 weekdays minus New Year = 20.
    assert means["len"].to_list() == [20 * 16, 20 * 16]
    assert hourly["price"].n_unique() > 2  # the profile actually shaped it


def test_hourly_atc_counts_dst_hours() -> None:
    c = ForwardCurve(
        ASOF,
        ("Nov26",),
        np.array(["2026-11-01"], dtype="datetime64[D]"),
        np.array(["2026-11-30"], dtype="datetime64[D]"),
        np.array([60.0]),
        "USD/MWh",
    )
    hourly = c.to_hourly("America/New_York")
    assert hourly.height == 30 * 24 + 1
    assert hourly["ts_utc"][0] == datetime(2026, 11, 1, 4, tzinfo=UTC)  # midnight EDT


def test_from_settlements() -> None:
    contracts = CL.active(ASOF, 2)
    rows = [
        {
            "trade_date": td,
            "root": "CL",
            "contract": c.code,
            "delivery_start": c.delivery_start,
            "delivery_end": c.delivery_end,
            "settle": px,
            "volume": 1,
            "open_interest": 1,
            "source": "test",
            "unit": "USD/bbl",
            "currency": "USD",
            "available_utc": datetime(2026, 10, 8, 19, 30, tzinfo=UTC),
        }
        for td, shift in ((ASOF, 0.0), (date(2026, 10, 7), 5.0))
        for c, px in zip(contracts, [70.0 + shift, 71.0 + shift], strict=True)
    ]
    frame = pl.DataFrame(rows, schema=SCHEMAS["futures_settlements"])
    curve = ForwardCurve.from_settlements(frame, "CL", ASOF)
    assert curve.labels == ("CLX26", "CLZ26")
    assert curve.price.tolist() == [70.0, 71.0]
    with pytest.raises(ValueError, match="no NG settlements"):
        ForwardCurve.from_settlements(frame, "NG", ASOF)
