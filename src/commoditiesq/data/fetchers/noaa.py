"""NOAA NCEI GHCNh: hourly station observations, keyless, one file per station-year."""

from datetime import timedelta

import polars as pl

from .. import http
from ..datasets import WeatherObsQuery
from ..fetcher import Fetcher, Raw, register

URL = (
    "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/"
    "by-year/{year}/psv/GHCNh_{station}_{year}.psv"
)

# GHCNh column -> (canonical variable, unit, physically plausible range)
VARIABLES = {
    "temperature": ("temperature", "degC", (-90.0, 60.0)),
    "dew_point_temperature": ("dew_point", "degC", (-90.0, 40.0)),
    "wind_speed": ("wind_speed", "m/s", (0.0, 115.0)),
}


@register
class NoaaGhcnh(Fetcher[WeatherObsQuery]):
    """Reports within +-30 min of an hour are averaged into that hour (METARs land near HH:51).

    available_utc = hour + 30 min, when the last report in the window exists.
    """

    dataset = "weather_obs"
    vendor = "noaa"
    query_type = WeatherObsQuery
    publish_lag = timedelta(days=7)

    def extract(self, query: WeatherObsQuery) -> Raw:
        raw = {}
        for station in query.stations:
            for year in range(query.start.year, query.end.year + 1):
                body = http.get(URL.format(station=station, year=year), timeout=300)
                if body is not None:
                    raw[f"{station}_{year}"] = body
        return raw

    def transform(self, raw: Raw, query: WeatherObsQuery) -> pl.DataFrame:
        if not raw:
            return self.empty()
        reports = pl.concat(
            pl.read_csv(
                body,
                separator="|",
                infer_schema=False,
                quote_char=None,
                columns=["STATION", "DATE", *VARIABLES],
            )
            for body in raw.values()
        )
        long = reports.unpivot(
            index=["STATION", "DATE"], variable_name="column", value_name="value"
        ).with_columns(
            pl.col("DATE")
            .str.to_datetime("%Y-%m-%dT%H:%M:%S", time_zone="UTC")
            .dt.round("1h")
            .alias("ts_utc"),
            pl.col("value").cast(pl.Float64, strict=False),
        )
        bounds = pl.lit(False)
        for column, (_, _, (lo, hi)) in VARIABLES.items():
            bounds = bounds | ((pl.col("column") == column) & pl.col("value").is_between(lo, hi))
        return (
            long.filter(bounds & pl.col("ts_utc").dt.date().is_between(query.start, query.end))
            .group_by("STATION", "ts_utc", "column")
            .agg(pl.col("value").mean())
            .select(
                "ts_utc",
                pl.col("STATION").alias("station"),
                pl.col("column").replace_strict({c: v[0] for c, v in VARIABLES.items()}).alias("variable"),
                "value",
                pl.lit("noaa_ghcnh").alias("source"),
                pl.col("column").replace_strict({c: v[1] for c, v in VARIABLES.items()}).alias("unit"),
                pl.lit(None, pl.String).alias("currency"),
                (pl.col("ts_utc") + timedelta(minutes=30)).alias("available_utc"),
            )
            .sort("station", "ts_utc", "variable")
        )
