from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from commoditiesq.weather import Region, daily_degree_days, ensemble_summary, normals, revisions, vs_normal


def _hourly(station: str, start: datetime, temps_c: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts_utc": [start + timedelta(hours=i) for i in range(len(temps_c))],
            "station": station,
            "variable": "temperature",
            "value": temps_c,
            "unit": "degC",
        }
    )


def test_degree_days_use_min_max_average() -> None:
    # Local day in New York: 05:00 UTC .. 04:00 UTC next day (EST). Min 0C (32F), max 20C (68F).
    # 6 hours at 0C, 18 at 20C: (max + min) / 2 = 10C = 50F, while the hourly mean
    # would be 15C = 59F. Published degree days use (max + min) / 2.
    temps = [0.0] * 6 + [20.0] * 18
    dd = daily_degree_days(_hourly("A", datetime(2025, 1, 15, 5, tzinfo=UTC), temps), "America/New_York")
    row = dd.row(0, named=True)
    assert row["date"] == date(2025, 1, 15)
    assert row["tavg_f"] == pytest.approx(50.0)
    assert row["hdd"] == pytest.approx(15.0)
    assert row["cdd"] == 0.0


def test_incomplete_days_and_wrong_units_are_rejected() -> None:
    short = _hourly("A", datetime(2025, 1, 15, 5, tzinfo=UTC), [10.0] * 10)
    assert daily_degree_days(short, "America/New_York").is_empty()
    with pytest.raises(ValueError, match="degC"):
        daily_degree_days(short.with_columns(pl.lit("degF").alias("unit")), "America/New_York")


def _daily(rows: list[tuple[str, date, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "tavg_f": [65.0 - r[2] for r in rows],
            "hdd": [r[2] for r in rows],
            "cdd": [0.0] * len(rows),
        }
    )


def test_region_weights_and_coverage() -> None:
    region = Region("test", {"A": 3.0, "B": 1.0})
    d1, d2 = date(2025, 1, 1), date(2025, 1, 2)
    out = region.degree_days(_daily([("A", d1, 20.0), ("B", d1, 40.0), ("B", d2, 40.0)]))
    # d2 has only B (25% of the weight), below the 80% default: dropped.
    assert out["date"].to_list() == [d1]
    assert out["hdd"].item() == pytest.approx((3 * 20 + 1 * 40) / 4)
    # With A alone (75%) allowed, weights renormalize over the stations present.
    only_a = region.degree_days(_daily([("A", d1, 20.0)]), min_coverage=0.5)
    assert only_a["hdd"].item() == pytest.approx(20.0)


def test_normals_fold_leap_day_and_anomalies() -> None:
    rows = [("A", date(y, 2, 28), 30.0 + y - 2020) for y in range(2020, 2025)]
    rows.append(("A", date(2020, 2, 29), 100.0))  # leap day joins 28 Feb
    norm = normals(_daily(rows), last_year=2024, years=5)
    feb28 = norm.filter((pl.col("month") == 2) & (pl.col("day") == 28))
    assert feb28["hdd_normal"].item() == pytest.approx((30 + 31 + 32 + 33 + 34 + 100) / 6)
    assert feb28["n_years"].item() == 5

    out = vs_normal(_daily([("A", date(2025, 2, 28), 40.0)]), norm)
    assert out["hdd_anomaly"].item() == pytest.approx(40.0 - (30 + 31 + 32 + 33 + 34 + 100) / 6)


def _forecasts(values: list[tuple[datetime, int, float]]) -> pl.DataFrame:
    valid = datetime(2025, 1, 10, tzinfo=UTC)
    return pl.DataFrame(
        {
            "issued_utc": [v[0] for v in values],
            "valid_utc": valid,
            "location": "NYC",
            "model": "gefs",
            "member": [v[1] for v in values],
            "variable": "temperature",
            "value": [v[2] for v in values],
        }
    )


def test_ensemble_summary() -> None:
    run = datetime(2025, 1, 5, tzinfo=UTC)
    s = ensemble_summary(_forecasts([(run, m, float(m)) for m in range(11)]))
    assert s["members"].item() == 11
    assert s["mean"].item() == pytest.approx(5.0)
    assert s["p10"].item() == pytest.approx(1.0)


def test_revisions_compare_consecutive_runs_per_member() -> None:
    r1, r2, r3 = (datetime(2025, 1, d, tzinfo=UTC) for d in (5, 6, 7))
    rev = revisions(_forecasts([(r1, 0, 10.0), (r2, 0, 8.0), (r3, 0, 9.5), (r1, 1, 5.0), (r2, 1, 5.0)]))
    m0 = rev.filter(pl.col("member") == 0).sort("issued_utc")
    assert m0["revision"].to_list() == [-2.0, 1.5]
    assert m0["prev_issued_utc"].to_list() == [r1, r2]
    assert rev.filter(pl.col("member") == 1)["revision"].to_list() == [0.0]
