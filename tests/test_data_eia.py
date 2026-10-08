"""EIA fetchers (keyless XLS downloads) against recorded files in tests/fixtures/.

Goals:
- inventories: weekly gas storage (Lower 48 and the five regions) and
  petroleum stocks, in the canonical inventories schema, with point-in-time
  release stamps that are never earlier than EIA's actual release.
- futures_settlements: EIA's NYMEX contract 1-4 series mapped onto real
  contract codes with the M1 expiry calendars.
"""

import gzip
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import FuturesQuery, InventoryQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES, INVENTORY_SERIES, _read, weekly_release_utc
from commoditiesq.instruments import CL

FIXTURES = Path(__file__).parent / "fixtures"
REGIONS = ["east", "midwest", "south_central", "mountain", "pacific"]


def _xls(series_id: str) -> bytes:
    return gzip.decompress((FIXTURES / f"eia_{series_id}.xls.gz").read_bytes())


def _inventories(names: list[str], start: date, end: date) -> pl.DataFrame:
    f = fetcher("inventories", "eia")
    q = InventoryQuery(start, end, tuple(names))
    raw = {n: _xls(INVENTORY_SERIES[n].file) for n in names}
    return validate(f.transform(raw, q), "inventories")


def _futures(root: str, contracts: int, start: date, end: date) -> pl.DataFrame:
    f = fetcher("futures_settlements", "eia")
    q = FuturesQuery(start, end, (root,), contracts)
    raw = {f"{root}{n}": _xls(FUTURES_SERIES[root][n - 1]) for n in range(1, contracts + 1)}
    return validate(f.transform(raw, q), "futures_settlements")


# --- inventories --------------------------------------------------------------------------


def test_lower48_storage_values_and_labels() -> None:
    df = _inventories(["working_gas_lower48"], date(2010, 1, 1), date(2026, 10, 2))
    by_week = dict(zip(df["period_end"], df["value"], strict=True))
    assert by_week[date(2010, 1, 1)] == 3117
    assert by_week[date(2026, 10, 2)] == 3500
    assert set(df["series"]) == {"working_gas"}
    assert set(df["region"]) == {"Lower 48"}
    assert set(df["unit"]) == {"Bcf"}
    assert df["currency"].null_count() == df.height


def test_query_range_is_respected() -> None:
    df = _inventories(["working_gas_lower48"], date(2026, 9, 1), date(2026, 9, 30))
    assert df["period_end"].is_between(date(2026, 9, 1), date(2026, 9, 30)).all()
    assert df.height == 4  # Fridays 5, 12, 19, 26 Sep 2026


def test_regions_sum_to_lower48() -> None:
    names = ["working_gas_lower48"] + [f"working_gas_{r}" for r in REGIONS]
    df = _inventories(names, date(2024, 1, 1), date(2026, 10, 2))
    wide = df.pivot(on="region", index="period_end", values="value")
    regional = wide.select(pl.sum_horizontal(pl.exclude("period_end", "Lower 48"))).to_series()
    gap = (wide["Lower 48"] - regional).abs()
    # EIA rounds each region and the total independently, so allow a few Bcf.
    assert (gap <= 3).all()
    assert wide.filter(pl.col("period_end") == date(2026, 10, 2))["Lower 48"].item() == 3500


def test_region_labels() -> None:
    """A swapped region code would still sum to Lower 48, so pin each region's value."""
    names = [f"working_gas_{r}" for r in REGIONS]
    df = _inventories(names, date(2026, 10, 2), date(2026, 10, 2))
    by_region = dict(zip(df["region"], df["value"], strict=True))
    assert by_region == {"East": 862, "Midwest": 1010, "South Central": 1076, "Mountain": 253, "Pacific": 299}


def test_crude_stocks() -> None:
    df = _inventories(["crude_commercial"], date(2026, 9, 1), date(2026, 10, 2))
    row = df.filter(pl.col("period_end") == date(2026, 10, 2)).row(0, named=True)
    assert row["value"] == 424134
    assert (row["series"], row["region"], row["unit"]) == ("crude_commercial", "US", "kbbl")
    # WPSR: Wednesday 7 Oct 2026, 10:30 EDT.
    assert row["available_utc"] == datetime(2026, 10, 7, 14, 30, tzinfo=UTC)


def test_storage_release_stamp() -> None:
    df = _inventories(["working_gas_lower48"], date(2026, 10, 2), date(2026, 10, 2))
    # Storage report: Thursday 8 Oct 2026, 10:30 EDT.
    assert df["available_utc"].item() == datetime(2026, 10, 8, 14, 30, tzinfo=UTC)


@pytest.mark.parametrize(
    ("period_end", "report", "expected"),
    [
        # Normal weeks.
        (date(2026, 10, 2), "gas", datetime(2026, 10, 8, 14, 30, tzinfo=UTC)),
        (date(2026, 10, 2), "petroleum", datetime(2026, 10, 7, 14, 30, tzinfo=UTC)),
        # Labor Day (Mon 1 Sep 2025): the WPSR slips to Thursday; stamped 12:00 ET, not before.
        (date(2025, 8, 29), "petroleum", datetime(2025, 9, 4, 16, 0, tzinfo=UTC)),
        # Thanksgiving week 2025: storage actually came out Wed 26 Nov; Friday noon is later, never earlier.
        (date(2025, 11, 21), "gas", datetime(2025, 11, 28, 17, 0, tzinfo=UTC)),
        # Thanksgiving falls after the Wednesday WPSR: no delay.
        (date(2025, 11, 21), "petroleum", datetime(2025, 11, 26, 15, 30, tzinfo=UTC)),
    ],
)
def test_weekly_release_utc(period_end: date, report: str, expected: datetime) -> None:
    assert weekly_release_utc(period_end, report) == expected  # type: ignore[arg-type]


def test_unknown_inventory_series() -> None:
    with pytest.raises(ValueError, match="unknown EIA inventory series"):
        fetcher("inventories", "eia").extract(InventoryQuery(date(2025, 1, 1), date(2025, 1, 2), ("nope",)))


# --- futures ------------------------------------------------------------------------------


def test_negative_wti_settlement_maps_to_may_2020() -> None:
    df = _futures("CL", 2, date(2020, 4, 17), date(2020, 4, 23))
    on = {(r["trade_date"], r["contract"]): r for r in df.iter_rows(named=True)}
    neg = on[(date(2020, 4, 20), "CLK20")]
    assert neg["settle"] == -37.63
    assert neg["delivery_start"] == date(2020, 5, 1)
    assert neg["unit"] == "USD/bbl"
    assert neg["volume"] is None
    # CLK20's last trading day was 21 Apr: still contract 1 that day, CLM20 from the 22nd.
    assert (date(2020, 4, 21), "CLK20") in on
    assert (date(2020, 4, 22), "CLM20") in on
    assert (date(2020, 4, 20), "CLM20") in on  # contract 2


def test_ng_contract_mapping() -> None:
    df = _futures("NG", 1, date(2024, 4, 1), date(2024, 4, 5))
    last = df.filter(pl.col("trade_date") == date(2024, 4, 5)).row(0, named=True)
    assert last["contract"] == "NGK24"  # May 2024 expired 26 Apr
    assert last["settle"] == 1.785
    assert last["unit"] == "USD/MMBtu"


def test_eia_contract_1_rolls_on_our_expiry_calendar() -> None:
    """Independent check of the M1 CL calendar against EIA's own roll.

    Uses EIA's raw contract 1 and 2 series, not our mapping. Adjacent
    contracts move almost in parallel, so |change in c1 - change in c2| is
    tiny on ordinary days. The day EIA relabels contract 1 (the first day
    after the old contract expires) that residual jumps by the calendar
    spread. Measured relative to our expiry dates, the jump must land on
    day +1: on day +2 if our calendar were a day early, day 0 if late.
    (Expiry day itself is also elevated: the expiring contract trades on
    its own as it converges to physical.)
    """
    c1 = _read(_xls("RCLC1d")).rename({"value": "c1"})
    c2 = _read(_xls("RCLC2d")).rename({"value": "c2"})
    s = (
        c1.join(c2, on="date")
        .filter(pl.col("date").is_between(date(2010, 1, 1), date(2024, 4, 5)))
        .sort("date")
        .with_columns(
            (pl.col("c1").diff() - pl.col("c2").diff()).abs().alias("residual"),
            pl.int_range(pl.len()).alias("i"),
        )
    )
    expiries = sorted({CL.contract(y, m).expiry for y in range(2010, 2025) for m in range(1, 13)})
    at_expiry = s.filter(pl.col("date").is_in(expiries))["i"].to_list()
    assert len(at_expiry) > 150  # every expiry date is an EIA trading day

    def median_at(offset: int) -> float:
        rows = s.filter(pl.col("i").is_in([i + offset for i in at_expiry]))
        return float(rows["residual"].median())  # type: ignore[arg-type]

    baseline = float(s["residual"].median())  # type: ignore[arg-type]
    by_offset = {k: median_at(k) for k in range(-2, 4)}
    assert max(by_offset, key=by_offset.__getitem__) == 1
    assert by_offset[1] > 3 * baseline
    assert by_offset[2] < 1.5 * baseline  # back to normal once rolled


def test_futures_validates_contract_count() -> None:
    with pytest.raises(ValueError, match="1-4"):
        fetcher("futures_settlements", "eia").extract(
            FuturesQuery(date(2020, 1, 1), date(2020, 1, 2), ("CL",), 5)
        )
    with pytest.raises(ValueError, match="no EIA futures"):
        fetcher("futures_settlements", "eia").extract(
            FuturesQuery(date(2020, 1, 1), date(2020, 1, 2), ("BZ",), 1)
        )
