"""ISO power prices via gridstatus, against recorded gridstatus output in tests/fixtures/.

Goals: one power_lmp schema across ISOs; canonical market names (DA, RT,
RT15, RT5) mapped per ISO; UTC timestamps from each ISO's local clock
(MISO runs on EST year-round); conservative point-in-time stamps;
unsupported (ISO, market) pairs rejected before any network call.
gridstatus itself is not needed to run these tests.
"""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import LoadQuery, PowerLmpQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.gridstatus import LOAD_LAG

FIXTURES = Path(__file__).parent / "fixtures"
DAY = date(2026, 9, 15)


def _lmp(fixture: str, iso: str, market: str = "DA", locations: tuple[str, ...] = ()) -> pl.DataFrame:
    f = fetcher("power_lmp", "gridstatus")
    q = PowerLmpQuery(DAY, DAY, iso, market, locations)
    return validate(f.transform({"lmp": (FIXTURES / fixture).read_bytes()}, q), "power_lmp")


def test_nyiso_day_ahead() -> None:
    df = _lmp("gridstatus_nyiso_da.csv", "NYISO")
    assert df.height == 48
    assert set(df["node"]) == {"N.Y.C.", "CAPITL"}
    assert set(df["iso"]) == {"NYISO"}
    assert set(df["market"]) == {"DA"}
    assert set(df["interval_minutes"]) == {60}
    assert df["ts_utc"].min() == datetime(2026, 9, 15, 4, tzinfo=UTC)  # midnight EDT
    # Components reconcile for NYISO (gridstatus sign convention).
    assert ((df["lmp"] - (df["energy"] + df["congestion"] + df["loss"])).abs() < 1e-9).all()
    assert set(df["unit"]) == {"USD/MWh"}


def test_day_ahead_known_the_afternoon_before() -> None:
    df = _lmp("gridstatus_nyiso_da.csv", "NYISO")
    # Every hour of 15 Sep is stamped 18:00 EDT on 14 Sep.
    assert set(df["available_utc"]) == {datetime(2026, 9, 14, 22, tzinfo=UTC)}


def test_miso_runs_on_eastern_standard_time() -> None:
    df = _lmp("gridstatus_miso_da.csv", "MISO")
    assert df["ts_utc"].min() == datetime(2026, 9, 15, 5, tzinfo=UTC)  # midnight EST, not EDT
    assert set(df["available_utc"]) == {datetime(2026, 9, 14, 23, tzinfo=UTC)}  # 18:00 EST


def test_location_filter() -> None:
    df = _lmp("gridstatus_miso_da.csv", "MISO", locations=("INDIANA.HUB",))
    assert set(df["node"]) == {"INDIANA.HUB"}
    assert df.height == 24


def test_ercot_settlement_point_prices_have_no_components() -> None:
    df = _lmp("gridstatus_ercot_da.csv", "ERCOT")
    assert "HB_HOUSTON" in set(df["node"])
    assert df["energy"].null_count() == df.height
    assert df["lmp"].null_count() == 0
    assert df["ts_utc"].min() == datetime(2026, 9, 15, 5, tzinfo=UTC)  # midnight CDT


def test_real_time_five_minute() -> None:
    df = _lmp("gridstatus_nyiso_rt5.csv", "NYISO", "RT5")
    assert set(df["interval_minutes"]) == {5}
    assert set(df["market"]) == {"RT5"}
    # Real-time: stamped 15 minutes after the interval ends.
    lag = df["available_utc"] - (df["ts_utc"] + timedelta(minutes=5))
    assert set(lag) == {timedelta(minutes=15)}


@pytest.mark.parametrize(
    ("iso", "market", "match"),
    [
        ("ERCOT", "RT5", "not available"),
        ("MISO", "RT5", "not available"),
        ("PJM", "DA", "unsupported ISO"),
        ("NYISO", "XX", "market must be"),
    ],
)
def test_unsupported_requests_fail_before_network(iso: str, market: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        fetcher("power_lmp", "gridstatus").extract(PowerLmpQuery(DAY, DAY, iso, market, ()))


class _FakeFrame:
    def to_csv(self, index: bool) -> str:
        return "Time,Interval Start,Interval End,Location,Location Type,Market,SPP\n"


def test_ercot_is_fetched_one_delivery_day_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """gridstatus' ERCOT get_spp(date, end=...) returned the following day's prices
    (found in a live run), so extract asks for each delivery day on its own."""
    import sys
    import types

    calls: list[tuple[object, dict[str, object]]] = []

    class Ercot:
        def get_spp(self, date: object, **kw: object) -> _FakeFrame:
            calls.append((date, kw))
            return _FakeFrame()

    monkeypatch.setitem(sys.modules, "gridstatus", types.SimpleNamespace(Ercot=Ercot))
    fetcher("power_lmp", "gridstatus").extract(PowerLmpQuery(date(2026, 9, 14), date(2026, 9, 16), "ERCOT"))
    assert [c[0] for c in calls] == [date(2026, 9, 14), date(2026, 9, 15), date(2026, 9, 16)]
    assert all("end" not in kw for _, kw in calls)


# --- load ----------------------------------------------------------------------------------------


def _load(fixture: str, iso: str, zones: tuple[str, ...] = ()) -> pl.DataFrame:
    f = fetcher("load", "gridstatus")
    q = LoadQuery(date(2024, 7, 1), date(2024, 7, 1), iso, zones)
    return validate(f.transform({"load": (FIXTURES / fixture).read_bytes()}, q), "load")


def test_nyiso_load_zones_and_total() -> None:
    df = _load("gridstatus_nyiso_load.csv", "NYISO")
    zones = set(df["zone"])
    assert "TOTAL" in zones
    assert {"N.Y.C.", "CAPITL", "WEST"} <= zones
    assert len(zones) == 12  # 11 zones + the NYCA total
    assert df.filter(pl.col("zone") == "TOTAL").height == 288  # 5-minute data
    assert df["ts_utc"].min() == datetime(2024, 7, 1, 4, tzinfo=UTC)
    assert set(df["unit"]) == {"MW"}
    # The zones add up to the total, interval by interval.
    by_ts = df.group_by("ts_utc").agg(
        pl.col("load_mw").filter(pl.col("zone") != "TOTAL").sum().alias("zones"),
        pl.col("load_mw").filter(pl.col("zone") == "TOTAL").first().alias("total"),
    )
    assert ((by_ts["zones"] - by_ts["total"]).abs() / by_ts["total"] < 0.01).all()


def test_load_zone_filter() -> None:
    df = _load("gridstatus_nyiso_load.csv", "NYISO", ("N.Y.C.",))
    assert set(df["zone"]) == {"N.Y.C."}


def test_load_is_available_after_the_interval_ends() -> None:
    """A 5-minute load value is not known at its interval start: it is stamped at the
    interval's end plus the posting lag (it used to be start + 15 minutes)."""
    df = _load("gridstatus_nyiso_load.csv", "NYISO")
    gap = (df["available_utc"] - df["ts_utc"]).unique().to_list()
    assert gap == [timedelta(minutes=5) + LOAD_LAG]


def test_load_uses_the_interval_end_column_when_given() -> None:
    body = (
        b"Interval Start,Interval End,Load\n"
        b"2024-07-01 00:00:00-04:00,2024-07-01 01:00:00-04:00,100\n"
        b"2024-07-01 01:00:00-04:00,2024-07-01 02:00:00-04:00,110\n"
    )
    q = LoadQuery(date(2024, 7, 1), date(2024, 7, 1), "NYISO")
    df = fetcher("load", "gridstatus").transform({"load": body}, q)
    assert (df["available_utc"] - df["ts_utc"]).to_list() == [timedelta(hours=1) + LOAD_LAG] * 2
