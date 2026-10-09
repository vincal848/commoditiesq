"""Build the real-data fixtures the fundamentals tests use, with the library's own fetchers.

Run from the repo root (needs network and the [iso] extra):
    python scripts/make_fundamentals_fixtures.py

Writes:
    tests/fixtures/nyiso_daily_load_weather.csv  date, load_mw (daily mean NYCA load),
                                                  hdd, cdd (Central Park, base 65F), 2023-2024
    tests/fixtures/nyiso_hourly_2024_07.csv       ts_utc, load_mw (hourly mean NYCA load),
                                                  da_energy (NYISO day-ahead energy component,
                                                  USD/MWh), henry_hub (USD/MMBtu), July 2024
    tests/fixtures/nyiso_hourly_2024_summer.csv   the same, June-August 2024, with the previous
                                                  trading day's Henry Hub
"""

from pathlib import Path

import polars as pl

import commoditiesq as cq

OUT = Path(__file__).parent.parent / "tests" / "fixtures"
NY = "America/New_York"


def hourly_load(start: str, end: str) -> pl.DataFrame:
    load = cq.get("load", "gridstatus", start=start, end=end, iso="NYISO", zones=["TOTAL"])
    return (
        load.with_columns(pl.col("ts_utc").dt.truncate("1h"))
        .group_by("ts_utc")
        .agg(pl.col("load_mw").mean())
        .sort("ts_utc")
    )


def daily() -> None:
    load = hourly_load("2023-01-01", "2024-12-31")
    by_day = (
        load.with_columns(pl.col("ts_utc").dt.convert_time_zone(NY).dt.date().alias("date"))
        .group_by("date")
        .agg(pl.col("load_mw").mean(), pl.len().alias("hours"))
        .filter(pl.col("hours") >= 23)  # DST days have 23 or 25
        .drop("hours")
    )
    # One extra UTC day so the last New York day is complete.
    obs = cq.get("weather_obs", "noaa", start="2023-01-01", end="2025-01-01", stations=["USW00094728"])
    dd = cq.weather.daily_degree_days(obs, tz=NY).select("date", "hdd", "cdd")
    out = by_day.join(dd, on="date").sort("date")
    out.write_csv(OUT / "nyiso_daily_load_weather.csv")
    print("daily", out.shape)


def hourly(start: str, end: str, name: str, gas_lag_days: int = 0) -> None:
    """Hourly load, day-ahead energy and Henry Hub. gas_lag_days=1 uses only gas prices from before
    each delivery day (the day-ahead market clears the day before)."""
    load = hourly_load(start, end)
    lmp = cq.get("power_lmp", "gridstatus", start=start, end=end, iso="NYISO", locations=["N.Y.C."])
    gas = cq.get("spot_prices", "fred", start="2024-05-20", end=end, locations=["Henry Hub"])
    gas_daily = gas.select(
        (pl.col("ts_utc").dt.date() + pl.duration(days=gas_lag_days)).alias("date"),
        pl.col("price").alias("henry_hub"),
    ).sort("date")
    out = (
        load.join(lmp.select("ts_utc", pl.col("energy").alias("da_energy")), on="ts_utc")
        .with_columns(pl.col("ts_utc").dt.convert_time_zone(NY).dt.date().alias("date"))
        .sort("date")
        .join_asof(gas_daily, on="date", strategy="backward")
        .drop("date")
        .sort("ts_utc")
    )
    out.write_csv(OUT / name)
    print(name, out.shape)


if __name__ == "__main__":
    daily()
    hourly("2024-07-01", "2024-07-31", "nyiso_hourly_2024_07.csv")
    hourly("2024-06-01", "2024-08-31", "nyiso_hourly_2024_summer.csv", gas_lag_days=1)
