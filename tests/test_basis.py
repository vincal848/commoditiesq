"""Location basis curves.

Goals:
- with_basis adds basis to the benchmark period by period (matched by dates, not labels),
  keeps the location's labels, and refuses mismatched units or dates;
- monthly_basis recovers a known seasonal basis from two noisy daily series, using only the
  timestamps both have; seasonal_basis averages it by calendar month; basis_curve projects it
  onto a benchmark curve; power months follow the local time zone.
"""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from commoditiesq.curves import ForwardCurve, basis_curve, monthly_basis, seasonal_basis, with_basis

ASOF = date(2026, 1, 2)
TRUE_BASIS = {m: -0.4 + 0.3 * np.cos(2 * np.pi * (m - 1) / 12) for m in range(1, 13)}  # winter tighter


def _curve(prices: list[float], labels: str = "HH") -> ForwardCurve:
    starts = [date(2026, m, 1) for m in range(2, 2 + len(prices))]
    ends = [(d.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1) for d in starts]
    return ForwardCurve(
        ASOF,
        tuple(f"{labels}{d:%b%y}" for d in starts),
        np.array(starts, dtype="datetime64[D]"),
        np.array(ends, dtype="datetime64[D]"),
        np.array(prices, dtype=np.float64),
        "USD/MMBtu",
    )


def _spot(years: range, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    days = [date(y, 1, 1) + timedelta(days=i) for y in years for i in range(365)]
    hub = 3.0 + np.cumsum(rng.normal(0, 0.05, len(days)))
    loc = hub + np.array([TRUE_BASIS[d.month] for d in days]) + rng.normal(0, 0.1, len(days))
    stamps = [datetime(d.year, d.month, d.day, tzinfo=UTC) for d in days]
    utc = pl.Datetime("us", "UTC")
    return pl.concat(
        [
            pl.DataFrame(
                {"ts_utc": stamps, "location": "Henry Hub", "price": hub}, schema_overrides={"ts_utc": utc}
            ),
            pl.DataFrame(
                {"ts_utc": stamps, "location": "Waha", "price": loc}, schema_overrides={"ts_utc": utc}
            ),
        ]
    )


def test_with_basis_adds_by_delivery_period() -> None:
    hub = _curve([3.2, 3.0, 2.8, 2.9])
    basis = replace(_curve([-0.5, -0.6, -0.4], labels="WAHA"))  # three of the four months
    loc = with_basis(hub, basis)
    assert loc.labels == basis.labels
    assert loc.price.tolist() == pytest.approx([2.7, 2.4, 2.4])
    with pytest.raises(ValueError, match="units"):
        with_basis(hub, replace(basis, unit="USD/MWh"))
    with pytest.raises(ValueError, match="different dates"):
        with_basis(hub, replace(basis, asof=date(2026, 1, 5)))


def test_monthly_and_seasonal_basis_recover_the_truth() -> None:
    spot = _spot(range(2018, 2024))
    monthly = monthly_basis(spot, "Waha", "Henry Hub")
    assert monthly.height == 6 * 12
    assert min(monthly["n"].to_list()) >= 28
    season = seasonal_basis(monthly)
    assert season["calendar_month"].to_list() == list(range(1, 13))
    assert season["years"].to_list() == [6] * 12
    err = np.array(season["basis"].to_list()) - np.array([TRUE_BASIS[m] for m in range(1, 13)])
    assert np.abs(err).max() < 0.03  # 0.1 noise over ~180 days per calendar month
    assert seasonal_basis(monthly, since=date(2022, 1, 1))["years"].to_list() == [2] * 12


def test_only_common_timestamps_count() -> None:
    spot = _spot(range(2023, 2024))
    jan = pl.col("ts_utc").dt.month() == 1
    gappy = spot.filter(~((pl.col("location") == "Henry Hub") & jan & (pl.col("ts_utc").dt.day() > 10)))
    monthly = monthly_basis(gappy, "Waha", "Henry Hub")
    assert monthly.filter(pl.col("month") == date(2023, 1, 1))["n"][0] == 10


def test_basis_curve_projects_the_season() -> None:
    hub = _curve([3.2, 3.0, 2.8, 2.9, 3.1])
    season = seasonal_basis(monthly_basis(_spot(range(2018, 2024)), "Waha", "Henry Hub"))
    curve = basis_curve(hub, season)
    expected = season.filter(pl.col("calendar_month").is_in([2, 3, 4, 5, 6]))["basis"].to_list()
    assert curve.price.tolist() == pytest.approx(expected)
    assert curve.labels[0] == "HHFeb26 basis"
    loc = with_basis(hub, curve)
    assert loc.price.tolist() == pytest.approx((hub.price + curve.price).tolist())
    with pytest.raises(ValueError, match="calendar months"):
        basis_curve(hub, season.filter(pl.col("calendar_month") != 3))


def test_power_months_follow_local_time() -> None:
    """Hourly LMPs: 23:00 New York time on 31 January is 04:00 UTC on 1 February. A UTC month
    cut puts that hour in February; with tz it stays in January, its delivery month."""
    stamps = [datetime(2024, 2, 1, 4, tzinfo=UTC), datetime(2024, 2, 1, 5, tzinfo=UTC)]  # 23:00 and 00:00 ET
    utc = pl.Datetime("us", "UTC")
    lmp = pl.DataFrame(
        {"ts_utc": stamps * 2, "node": ["ZONE"] * 2 + ["HUB"] * 2, "lmp": [50.0, 60.0, 40.0, 45.0]},
        schema_overrides={"ts_utc": utc},
    )
    local = monthly_basis(lmp, "ZONE", "HUB", location_col="node", price_col="lmp", tz="America/New_York")
    assert local.rows() == [(date(2024, 1, 1), 10.0, 1), (date(2024, 2, 1), 15.0, 1)]
    utc_months = monthly_basis(lmp, "ZONE", "HUB", location_col="node", price_col="lmp")
    assert utc_months.rows() == [(date(2024, 2, 1), 12.5, 2)]


def test_bad_inputs() -> None:
    spot = _spot(range(2023, 2024))
    with pytest.raises(ValueError, match="no 'Katy'"):
        monthly_basis(spot, "Katy", "Henry Hub")
    with pytest.raises(ValueError, match="repeated"):
        monthly_basis(pl.concat([spot, spot]), "Waha", "Henry Hub")
