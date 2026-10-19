"""Data layer: framework behavior, plus every fetcher's transform against recorded vendor responses."""

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest

import commoditiesq as cq
from commoditiesq.core.schemas import validate
from commoditiesq.data import http
from commoditiesq.data.cache import cache_path
from commoditiesq.data.datasets import CotQuery, Location, SpotQuery, WeatherForecastQuery, WeatherObsQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.cftc import release_utc

FIXTURES = Path(__file__).parent / "fixtures"


def _fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


# --- framework ------------------------------------------------------------------------


def test_query_normalizes_strings_and_lists() -> None:
    q = SpotQuery(start="2025-01-01", end="2025-01-10", locations=["Henry Hub"])  # type: ignore[arg-type]
    assert q.start == date(2025, 1, 1)
    assert q.locations == ("Henry Hub",)
    with pytest.raises(ValueError, match="after end"):
        SpotQuery(start=date(2025, 2, 1), end=date(2025, 1, 1), locations=("Henry Hub",))


def test_registry() -> None:
    assert cq.vendors("spot_prices") == ["fred"]
    assert cq.vendors("weather_obs") == ["noaa"]
    assert fetcher("cot_positions").vendor == "cftc"  # single vendor: no need to name it
    with pytest.raises(ValueError, match="no fetcher"):
        fetcher("not_a_dataset")
    with pytest.raises(ValueError, match="no 'bloomberg' fetcher"):
        fetcher("spot_prices", "bloomberg")


def test_data_home_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COMMODITIESQ_DATA", str(tmp_path / "env"))
    assert cq.get_data_home() == tmp_path / "env"
    assert cq.get_data_home(tmp_path / "arg") == tmp_path / "arg"


def test_cache_key_depends_on_the_query(tmp_path: Path) -> None:
    a = SpotQuery(date(2025, 1, 1), date(2025, 1, 10), ("Henry Hub",))
    b = SpotQuery(date(2025, 1, 1), date(2025, 1, 10), ("WTI Cushing",))
    assert cache_path(tmp_path, "fred", "spot_prices", a) == cache_path(tmp_path, "fred", "spot_prices", a)
    assert cache_path(tmp_path, "fred", "spot_prices", a) != cache_path(tmp_path, "fred", "spot_prices", b)


def _serve_fred(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def fake_get(url: str, params: dict[str, str] | None = None, **_: object) -> bytes:
        assert params is not None
        calls.append(params["id"])
        return _fixture(f"fred_{params['id']}.csv")

    monkeypatch.setattr(http, "get", fake_get)
    return calls


def test_get_caches_only_final_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _serve_fred(monkeypatch)
    query: dict[str, Any] = {
        "start": "2025-01-01",
        "end": "2025-01-10",
        "locations": ["Henry Hub"],
        "data_home": tmp_path,
    }

    # Too soon after the end date: the vendor may still add data, so nothing is cached.
    cq.get("spot_prices", "fred", now=datetime(2025, 1, 12, tzinfo=UTC), **query)
    cq.get("spot_prices", "fred", now=datetime(2025, 1, 12, tzinfo=UTC), **query)
    assert len(calls) == 2
    assert not list(tmp_path.rglob("*.parquet"))

    # Final: fetched once, then served from the cache.
    first = cq.get("spot_prices", "fred", now=datetime(2026, 1, 1, tzinfo=UTC), **query)
    second = cq.get("spot_prices", "fred", now=datetime(2026, 1, 1, tzinfo=UTC), **query)
    assert len(calls) == 3
    assert first.equals(second)

    cq.clear_data_home("fred", data_home=tmp_path)
    assert not list(tmp_path.rglob("*.parquet"))


def test_get_without_cache_never_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _serve_fred(monkeypatch)
    cq.get(
        "spot_prices", "fred", cache=False, data_home=tmp_path,
        start="2025-01-01", end="2025-01-10", locations=["Henry Hub"],
    )  # fmt: skip
    assert not list(tmp_path.rglob("*"))


# --- fetchers against recorded responses ------------------------------------------------


def test_fred_spot() -> None:
    f = fetcher("spot_prices", "fred")
    q = SpotQuery(date(2025, 1, 1), date(2025, 1, 10), ("Henry Hub", "WTI Cushing"))
    raw = {"Henry Hub": _fixture("fred_DHHNGSP.csv"), "WTI Cushing": _fixture("fred_DCOILWTICO.csv")}
    df = validate(f.transform(raw, q), "spot_prices")

    hh = df.filter(pl.col("location") == "Henry Hub")
    assert hh.height == 7
    assert hh["unit"].unique().to_list() == ["USD/MMBtu"]
    assert hh.filter(pl.col("ts_utc") == datetime(2025, 1, 10, tzinfo=UTC))["price"].item() == 4.13
    # 9 Jan 2025 (national day of mourning) is blank for WTI and must be dropped, not zero.
    wti = df.filter(pl.col("location") == "WTI Cushing")
    assert wti.height == 6
    assert datetime(2025, 1, 9, tzinfo=UTC) not in wti["ts_utc"].to_list()
    assert (df["available_utc"] - df["ts_utc"]).unique().to_list() == [timedelta(days=7)]


def test_fred_rejects_unknown_location() -> None:
    with pytest.raises(ValueError, match="unknown FRED spot location"):
        fetcher("spot_prices", "fred").extract(SpotQuery(date(2025, 1, 1), date(2025, 1, 2), ("Mars",)))


def test_noaa_ghcnh_hourly_averaging() -> None:
    f = fetcher("weather_obs", "noaa")
    q = WeatherObsQuery(date(2025, 1, 1), date(2025, 1, 1), ("USW00094728",))
    df = validate(f.transform({"USW00094728_2025": _fixture("ghcnh_USW00094728_2025.psv")}, q), "weather_obs")
    temp = df.filter(pl.col("variable") == "temperature")
    at = {t.hour: v for t, v in zip(temp["ts_utc"], temp["value"], strict=True)}
    assert at[1] == pytest.approx(8.9)  # the 00:51 report belongs to 01:00
    assert at[3] == pytest.approx((7.0 + 7.2 + 6.7 + 7.2 + 7.2 + 7.2) / 6)  # 02:46 .. 03:22
    assert at[4] == pytest.approx((7.2 + 7.2 + 7.0 + 7.2) / 4)  # 03:33 .. 03:51
    assert set(df["variable"]) == {"temperature", "dew_point", "wind_speed"}
    assert set(df.filter(pl.col("variable") == "wind_speed")["unit"]) == {"m/s"}
    assert (df["available_utc"] - df["ts_utc"]).unique().to_list() == [timedelta(minutes=30)]


def test_open_meteo_leads() -> None:
    f = fetcher("weather_forecast", "open_meteo")
    nyc = Location("NYC", 40.78, -73.97)
    q = WeatherForecastQuery(date(2025, 1, 1), date(2025, 1, 1), (nyc,), max_lead_days=2)
    df = validate(f.transform({"NYC": _fixture("open_meteo_nyc.json")}, q), "weather_forecast")
    assert df.height == 24 * 3
    midnight = datetime(2025, 1, 1, tzinfo=UTC)
    row = df.filter(
        (pl.col("valid_utc") == midnight) & (pl.col("issued_utc") == midnight - timedelta(days=2))
    )
    assert row["value"].item() == 9.8  # temperature_2m_previous_day2 at 00:00
    assert set(df["unit"]) == {"degC"}
    assert (df["available_utc"] - df["issued_utc"]).unique().to_list() == [timedelta(hours=6)]


def test_cftc_categories_reconcile_to_open_interest() -> None:
    f = fetcher("cot_positions", "cftc")
    q = CotQuery(date(2026, 9, 1), date(2026, 9, 30), ("067651",))
    df = validate(f.transform({"067651": _fixture("cftc_067651.json")}, q), "cot_positions")
    assert df["report_date"].n_unique() == 2
    # Every trader is in exactly one category, and a spread counts on both sides,
    # so longs + spreads and shorts + spreads each sum to open interest.
    totals = df.group_by("report_date").agg(
        (pl.col("long").sum() + pl.col("spread").sum()).alias("long_side"),
        (pl.col("short").sum() + pl.col("spread").sum()).alias("short_side"),
        pl.col("open_interest").first(),
    )
    assert (totals["long_side"] == totals["open_interest"]).all()
    assert (totals["short_side"] == totals["open_interest"]).all()


def test_cftc_release_times() -> None:
    # Normal week: Tuesday positions, released Friday 15:30 EDT = 19:30 UTC.
    assert release_utc(date(2026, 9, 29)) == datetime(2026, 10, 2, 19, 30, tzinfo=UTC)
    # Thanksgiving week: pushed to Monday 15:30 EST = 20:30 UTC, never earlier than the real release.
    assert release_utc(date(2024, 11, 26)) == datetime(2024, 12, 2, 20, 30, tzinfo=UTC)


@pytest.mark.parametrize("as_of", [date(2026, 9, 28), date(2026, 9, 30), date(2026, 10, 1)])
def test_cftc_off_tuesday_as_of_dates_release_that_friday(as_of: date) -> None:
    """An as-of date moved off Tuesday still releases on that week's Friday
    (Tuesday + 3 days used to land a Wednesday as-of on Saturday, a Thursday on Sunday)."""
    assert release_utc(as_of) == datetime(2026, 10, 2, 19, 30, tzinfo=UTC)


def test_empty_vendor_response_is_a_valid_empty_frame() -> None:
    f = fetcher("weather_obs", "noaa")
    df = f.transform({}, WeatherObsQuery(date(2025, 1, 1), date(2025, 1, 1), ("NOPE",)))
    assert validate(df, "weather_obs").is_empty()


def test_empty_and_unpublished_results_are_not_cached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An empty answer (file not posted yet, outage) or rows stamped after `now`
    (a preliminary release) must not be frozen in the cache."""
    monkeypatch.setattr(http, "get", lambda *a, **k: b"observation_date,DHHNGSP\n")
    query: dict[str, Any] = {"start": "2025-01-01", "end": "2025-01-10", "locations": ["Henry Hub"]}
    later = datetime(2026, 1, 1, tzinfo=UTC)
    assert cq.get("spot_prices", "fred", now=later, data_home=tmp_path, **query).is_empty()
    assert not list(tmp_path.rglob("*.parquet"))

    from commoditiesq.data import api

    f = fetcher("spot_prices", "fred")
    q = f.query_type(**query)
    future = pl.DataFrame({"available_utc": [later + timedelta(days=1)]})
    assert not api._cacheable(f, q, future, later)
    assert api._cacheable(f, q, future, later + timedelta(days=2))


@pytest.mark.parametrize(
    ("dataset", "vendor", "final_from"),
    [
        ("generators", "eia", datetime(2025, 10, 1, 4, tzinfo=UTC)),  # final EIA-860 for 2024
        ("fuel_receipts", "eia", datetime(2025, 10, 1, 4, tzinfo=UTC)),  # annual final EIA-923
        ("plant_generation", "eia", datetime(2025, 10, 1, 4, tzinfo=UTC)),
        ("futures_settlements", "eia", datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=8)),
        ("allowance_auctions", "carb", datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=35)),
    ],
)
def test_finality_follows_each_vendors_release_cycle(dataset: str, vendor: str, final_from: datetime) -> None:
    """A query ending 2024-12-31 is final only once the vendor's last revision is out
    (the old default was one day after the end for all of these)."""
    f = fetcher(dataset, vendor)
    extra: dict[str, Any] = {"roots": ["CL"]} if dataset == "futures_settlements" else {}
    q = f.query_type(start=date(2024, 1, 1), end=date(2024, 12, 31), **extra)
    assert not f.is_final(q, final_from - timedelta(seconds=1))
    assert f.is_final(q, final_from)


@pytest.mark.parametrize(
    ("as_of", "published"),
    [
        (date(2013, 10, 1), date(2013, 10, 25)),  # first report after the 2013 shutdown
        (date(2018, 12, 24), date(2019, 2, 1)),  # CFTC 7864-19
        (date(2019, 2, 26), date(2019, 3, 5)),
        (date(2025, 9, 30), date(2025, 11, 19)),  # CFTC 9147-25, a Wednesday
        (date(2025, 11, 10), date(2025, 12, 10)),  # the accelerated date, not 9138-25's 12 Dec
    ],
)
def test_cftc_shutdown_reports_are_stamped_when_they_came_out(as_of: date, published: date) -> None:
    """Reports held back by a shutdown were public weeks late; stamping them on their normal
    Friday would let a backtest read positioning before anyone could."""
    expected = datetime.combine(published, time(15, 30), ZoneInfo("America/New_York"))
    assert release_utc(as_of) == expected.astimezone(UTC)


def test_cftc_shutdown_table_is_never_early_and_in_order() -> None:
    from commoditiesq.data.fetchers.cftc import SHUTDOWN_RELEASES

    as_of = sorted(SHUTDOWN_RELEASES)
    published = [SHUTDOWN_RELEASES[d] for d in as_of]
    assert published == sorted(published)  # released in chronological order
    for d, p in SHUTDOWN_RELEASES.items():
        normal = d + timedelta(days=(4 - d.weekday()) % 7)  # that week's Friday
        assert p > normal
    # After each catch-up, the next report is on its normal Friday again.
    assert release_utc(date(2019, 3, 5)) == datetime(2019, 3, 8, 20, 30, tzinfo=UTC)
    assert release_utc(date(2025, 12, 23)).date() == date(2025, 12, 29)  # Christmas week: the Monday
