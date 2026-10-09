"""NOAA Climate Prediction Center: daily weighted degree days by census division, keyless.

Heating degree days come weighted by population or by households heating with a
given fuel (UtilityGas is the "gas-weighted HDD" gas desks use); cooling degree
days are published with population weights only. One file per year and series.
"""

from datetime import timedelta

import polars as pl

from .. import http
from ..datasets import DegreeDayQuery
from ..fetcher import Fetcher, Raw, register

URL = "https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/{year}/{weighting}.{kind}.txt"
HEATING_WEIGHTS = ("Population", "UtilityGas", "Electricity", "FuelOilKeroseneEtc", "BottledTankLPGas")
KIND = {"hdd": "Heating", "cdd": "Cooling"}
# Census division numbers as CPC labels them.
REGIONS = {
    "1": "New England",
    "2": "Middle Atlantic",
    "3": "East North Central",
    "4": "West North Central",
    "5": "South Atlantic",
    "6": "East South Central",
    "7": "West South Central",
    "8": "Mountain",
    "9": "Pacific",
    "CONUS": "CONUS",
}
# CPC updates the files the morning after; the end of the following day is a safe stamp.
AVAILABLE_LAG = timedelta(days=2)


def _check(query: DegreeDayQuery) -> None:
    if query.weighting not in HEATING_WEIGHTS:
        raise ValueError(f"weighting must be one of {HEATING_WEIGHTS}")
    unknown = [v for v in query.variables if v not in KIND]
    if unknown:
        raise ValueError(f"variables must be hdd and/or cdd, got {unknown}")
    if "cdd" in query.variables and query.weighting != "Population":
        raise ValueError("CPC publishes cooling degree days with Population weights only")


@register
class NoaaCpcDegreeDays(Fetcher[DegreeDayQuery]):
    dataset = "degree_days"
    vendor = "noaa_cpc"
    query_type = DegreeDayQuery
    publish_lag = timedelta(days=7)  # CPC can revise recent days

    def extract(self, query: DegreeDayQuery) -> Raw:
        _check(query)
        raw = {}
        for year in range(query.start.year, query.end.year + 1):
            for variable in query.variables:
                body = http.get(URL.format(year=year, weighting=query.weighting, kind=KIND[variable]))
                if body is not None:
                    raw[f"{year}_{query.weighting}_{variable}"] = body
        return raw

    def transform(self, raw: Raw, query: DegreeDayQuery) -> pl.DataFrame:
        _check(query)
        frames = []
        for key, body in raw.items():
            variable = key.rsplit("_", 1)[1]
            lines = body.decode("ascii", errors="replace").splitlines()
            header_at = next(i for i, line in enumerate(lines) if line.startswith("Region|"))
            dates = lines[header_at].split("|")[1:]
            for line in lines[header_at + 1 :]:
                cells = line.split("|")
                if cells[0] not in REGIONS:
                    continue
                frames.append(
                    pl.DataFrame({"date": dates, "value": cells[1 : len(dates) + 1]}).with_columns(
                        pl.lit(REGIONS[cells[0]]).alias("region"), pl.lit(variable).alias("variable")
                    )
                )
        if not frames:
            return self.empty()
        out = (
            pl.concat(frames)
            .with_columns(
                pl.col("date").str.to_date("%Y%m%d"),
                pl.col("value").cast(pl.Float64, strict=False),
            )
            .drop_nulls("value")
            .filter(pl.col("date").is_between(query.start, query.end))
        )
        if query.regions:
            out = out.filter(pl.col("region").is_in(query.regions))
        return out.select(
            "date",
            "region",
            pl.lit(query.weighting).alias("weighting"),
            "variable",
            "value",
            pl.lit("noaa_cpc").alias("source"),
            pl.lit("degF-day").alias("unit"),
            pl.lit(None, pl.String).alias("currency"),
            (pl.col("date").cast(pl.Datetime("us", "UTC")) + AVAILABLE_LAG).alias("available_utc"),
        ).sort("region", "variable", "date")
