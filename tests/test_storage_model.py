"""Weather-driven weekly gas storage estimate.

Goals:
- NOAA CPC fetcher: daily population- and gas-heating-weighted degree days by
  census division and CONUS, in a canonical degree_days schema;
- weekly_degree_days sums the EIA report week (Saturday through Friday) and
  refuses incomplete weeks;
- StorageModel recovers known coefficients; on real data (EIA Lower 48 storage,
  CPC gas-weighted HDD and population CDD) a walk-forward backtest over
  2016-2026, refit each January on prior data only, beats the 5-year-average
  change by a wide margin, and the weather it uses was public before each report.
"""

import gzip
from datetime import UTC, date, datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import DegreeDayQuery, InventoryQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import INVENTORY_SERIES, weekly_release_utc
from commoditiesq.fundamentals import StorageModel, walk_forward, weekly_change, weekly_degree_days

FIXTURES = Path(__file__).parent / "fixtures"


def _cpc(years: range, weighting: str, variable: str) -> pl.DataFrame:
    f = fetcher("degree_days", "noaa_cpc")
    kind = "Heating" if variable == "hdd" else "Cooling"
    raw = {
        f"{y}_{weighting}_{variable}": gzip.decompress(
            (FIXTURES / f"cpc_{y}_{weighting}.{kind}.txt.gz").read_bytes()
        )
        for y in years
    }
    q = DegreeDayQuery(date(years.start, 1, 1), date(years.stop - 1, 12, 31), weighting, (variable,))
    return validate(f.transform(raw, q), "degree_days")


# --- CPC fetcher ---------------------------------------------------------------------------------


def test_cpc_gas_weighted_heating_degree_days() -> None:
    df = _cpc(range(2024, 2025), "UtilityGas", "hdd")
    conus = df.filter(pl.col("region") == "CONUS")
    by_day = dict(zip(conus["date"], conus["value"], strict=True))
    assert by_day[date(2024, 1, 1)] == 28
    assert by_day[date(2024, 12, 31)] == 23
    assert conus.height == 366  # leap year
    assert set(df["region"]) == {
        "New England", "Middle Atlantic", "East North Central", "West North Central", "South Atlantic",
        "East South Central", "West South Central", "Mountain", "Pacific", "CONUS",
    }  # fmt: skip
    assert set(df["weighting"]) == {"UtilityGas"}
    assert set(df["variable"]) == {"hdd"}
    ne = df.filter((pl.col("region") == "New England") & (pl.col("date") == date(2024, 1, 1)))
    assert ne["value"].item() == 30
    # Published the next day; stamped conservatively at the end of the day after.
    first = conus.row(0, named=True)
    assert first["available_utc"] == datetime(2024, 1, 3, tzinfo=UTC)


def test_cpc_population_cooling() -> None:
    df = _cpc(range(2024, 2025), "Population", "cdd")
    conus = df.filter((pl.col("region") == "CONUS") & (pl.col("date") == date(2024, 7, 15)))
    assert conus["value"].item() == 15


def test_cpc_rejects_cooling_with_heating_weights() -> None:
    with pytest.raises(ValueError, match="cooling"):
        fetcher("degree_days", "noaa_cpc").extract(
            DegreeDayQuery(date(2024, 1, 1), date(2024, 1, 2), "UtilityGas", ("cdd",))
        )


# --- weekly aggregation --------------------------------------------------------------------------


def test_weekly_degree_days_sums_saturday_to_friday() -> None:
    days = pl.DataFrame(
        {"date": [date(2024, 1, 6) + timedelta(days=i) for i in range(14)], "value": list(range(14))}
    )
    weeks = weekly_degree_days(days, [date(2024, 1, 12), date(2024, 1, 19), date(2024, 1, 26)])
    assert weeks["value"].to_list() == [sum(range(7)), sum(range(7, 14)), None]  # last week incomplete


# --- model ---------------------------------------------------------------------------------------


def test_storage_model_recovers_coefficients() -> None:
    rng = np.random.default_rng(0)
    ends = [date(2015, 1, 2) + timedelta(weeks=i) for i in range(500)]
    doy = np.array([d.timetuple().tm_yday for d in ends]) / 365.25
    hdd = np.clip(150 * np.cos(2 * np.pi * doy) + rng.normal(0, 20, 500), 0, None)
    cdd = np.clip(-60 * np.cos(2 * np.pi * doy) + rng.normal(0, 10, 500), 0, None)
    change = 90 - 0.9 * hdd - 0.6 * cdd + 10 * np.sin(2 * np.pi * doy) + rng.normal(0, 3, 500)
    m = StorageModel.fit(pl.DataFrame({"period_end": ends, "change": change, "hdd": hdd, "cdd": cdd}))
    assert m.coef["hdd"] == pytest.approx(-0.9, abs=0.03)
    assert m.coef["cdd"] == pytest.approx(-0.6, abs=0.05)
    assert m.r2 > 0.98


@cache
def _real_weeks() -> pl.DataFrame:
    f = fetcher("inventories", "eia")
    raw = {
        "working_gas_lower48": gzip.decompress(
            (FIXTURES / f"eia_{INVENTORY_SERIES['working_gas_lower48'].file}.xls.gz").read_bytes()
        )
    }
    inv = f.transform(raw, InventoryQuery(date(2010, 1, 1), date(2026, 10, 2), ("working_gas_lower48",)))
    weeks = weekly_change(inv).drop_nulls("change").select("period_end", "change", "available_utc")
    hdd = _cpc(range(2009, 2027), "UtilityGas", "hdd").filter(pl.col("region") == "CONUS")
    cdd = _cpc(range(2009, 2027), "Population", "cdd").filter(pl.col("region") == "CONUS")
    ends = weeks["period_end"].to_list()
    return weeks.with_columns(
        weekly_degree_days(hdd, ends)["value"].alias("hdd"),
        weekly_degree_days(cdd, ends)["value"].alias("cdd"),
        weekly_degree_days(hdd, ends, column="available_utc", how="max")["available_utc"].alias("hdd_known"),
    ).drop_nulls(["hdd", "cdd"])


def test_weather_is_public_before_each_report() -> None:
    weeks = _real_weeks()
    released = [weekly_release_utc(d, "gas") for d in weeks["period_end"]]
    assert all(k < r for k, r in zip(weeks["hdd_known"], released, strict=True))


def test_walk_forward_beats_the_five_year_average() -> None:
    result = walk_forward(_real_weeks(), first_year=2016)
    assert result["period_end"].dt.year().min() == 2016
    model_mae = float((result["predicted"] - result["change"]).abs().mean())  # type: ignore[arg-type]
    bench_mae = float((result["benchmark"] - result["change"]).abs().mean())  # type: ignore[arg-type]
    assert result.height > 500
    assert model_mae < 0.7 * bench_mae, (model_mae, bench_mae)


def test_weather_signs() -> None:
    m = StorageModel.fit(_real_weeks())
    assert m.coef["hdd"] < 0  # cold weeks: bigger withdrawals
    assert m.coef["cdd"] < 0  # hot weeks: more gas burned for power, smaller injections


def test_walk_forward_cannot_see_the_year_it_predicts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every refit trains only on weeks before the year it then predicts."""
    from commoditiesq.fundamentals import storage_model

    seen: list[date] = []
    real_fit = storage_model.StorageModel.fit.__func__  # type: ignore[attr-defined]

    def recording_fit(cls: type, weeks: pl.DataFrame) -> StorageModel:
        seen.append(weeks["period_end"].max())  # type: ignore[arg-type]
        return real_fit(cls, weeks)  # type: ignore[no-any-return]

    monkeypatch.setattr(storage_model.StorageModel, "fit", classmethod(recording_fit))
    weeks = _real_weeks()
    out = walk_forward(weeks, first_year=2016)
    years = sorted({d.year for d in out["period_end"]})
    assert len(seen) == len(years)
    for last_trained, year in zip(seen, years, strict=True):
        assert last_trained < date(year, 1, 1), (last_trained, year)
