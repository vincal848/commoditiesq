"""Open-Meteo previous-runs API: archived NWP forecasts by lead time, keyless.

The free tier is licensed for non-commercial use only; research use is fine,
production use needs a commercial Open-Meteo plan or another forecast source.
"""

import json
import re
from datetime import timedelta

import polars as pl

from .. import http
from ..datasets import WeatherForecastQuery
from ..fetcher import Fetcher, Raw, register

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLES = {"temperature_2m": "temperature"}  # Open-Meteo name -> canonical
UNITS = {"°C": "degC"}
# GFS runs are published a few hours after their cycle time.
MODEL_LATENCY = timedelta(hours=6)
_COLUMN = re.compile(r"^(?P<var>.+?)(?:_previous_day(?P<lead>\d+))?$")


@register
class OpenMeteoForecast(Fetcher[WeatherForecastQuery]):
    """`<var>_previous_dayN` is the value forecast N x 24 h before the valid hour.

    issued_utc = valid_utc - N days (Open-Meteo's definition, not the exact
    model cycle); available_utc = issued_utc + MODEL_LATENCY. Lead 0 is the
    latest run, closer to an analysis than a forecast.
    """

    dataset = "weather_forecast"
    vendor = "open_meteo"
    query_type = WeatherForecastQuery

    def extract(self, query: WeatherForecastQuery) -> Raw:
        if not 0 <= query.max_lead_days <= 7:
            raise ValueError("Open-Meteo previous runs cover lead days 0-7")
        hourly = [
            f"{v}_previous_day{n}" if n else v for v in VARIABLES for n in range(query.max_lead_days + 1)
        ]
        raw = {}
        for loc in query.locations:
            body = http.get(
                URL,
                {
                    "latitude": str(loc.lat),
                    "longitude": str(loc.lon),
                    "hourly": ",".join(hourly),
                    "models": query.model,
                    "start_date": query.start.isoformat(),
                    "end_date": query.end.isoformat(),
                    "timezone": "UTC",
                },
            )
            if body is not None:
                raw[loc.name] = body
        return raw

    def transform(self, raw: Raw, query: WeatherForecastQuery) -> pl.DataFrame:
        frames = []
        for name, body in raw.items():
            payload = json.loads(body)
            hourly, units = payload["hourly"], payload["hourly_units"]
            valid = pl.Series(hourly["time"]).str.to_datetime("%Y-%m-%dT%H:%M", time_zone="UTC")
            for column, values in hourly.items():
                m = _COLUMN.match(column)
                if column == "time" or m is None or m["var"] not in VARIABLES:
                    continue
                lead = timedelta(days=int(m["lead"] or 0))
                frames.append(
                    pl.DataFrame({"valid_utc": valid, "value": pl.Series(values, dtype=pl.Float64)})
                    .drop_nulls("value")
                    .select(
                        (pl.col("valid_utc") - lead).alias("issued_utc"),
                        "valid_utc",
                        pl.lit(name).alias("location"),
                        pl.lit(query.model).alias("model"),
                        pl.lit(0, pl.Int32).alias("member"),
                        pl.lit(VARIABLES[m["var"]]).alias("variable"),
                        "value",
                        pl.lit("open_meteo").alias("source"),
                        pl.lit(UNITS.get(units[column], units[column])).alias("unit"),
                        pl.lit(None, pl.String).alias("currency"),
                        (pl.col("valid_utc") - lead + MODEL_LATENCY).alias("available_utc"),
                    )
                )
        return pl.concat(frames) if frames else self.empty()
