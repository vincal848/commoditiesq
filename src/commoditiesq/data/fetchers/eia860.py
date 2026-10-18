"""EIA-860 generator inventory (keyless yearly zip files): every operable US generator.

Generators come from the 3_1_Generator workbook; each plant's balancing
authority from 2___Plant.
"""

from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

import polars as pl

from ..datasets import GeneratorQuery
from ..fetcher import Fetcher, Raw, register
from .eia923 import read_sheet, zip_member

URLS = (
    "https://www.eia.gov/electricity/data/eia860/xls/eia860{year}.zip",
    "https://www.eia.gov/electricity/data/eia860/archive/xls/eia860{year}.zip",
)
_ET = ZoneInfo("America/New_York")


def available_utc(year: int) -> datetime:
    """A data year's final EIA-860 release is out by 1 October of the next year."""
    return datetime.combine(date(year + 1, 10, 1), time(), _ET).astimezone(UTC)


def _num(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Float64, strict=False)


@register
class EiaGenerators(Fetcher[GeneratorQuery]):
    dataset = "generators"
    vendor = "eia"
    query_type = GeneratorQuery

    def is_final(self, query: GeneratorQuery, now: datetime) -> bool:
        return available_utc(query.end.year) <= now

    def extract(self, query: GeneratorQuery) -> Raw:
        raw = {}
        for year in range(query.start.year, query.end.year + 1):
            urls = tuple(u.format(year=year) for u in URLS)
            plant, generator = zip_member(urls, "2___Plant"), zip_member(urls, "3_1_Generator")
            if plant is not None and generator is not None:
                raw[f"{year}/plant"], raw[f"{year}/generator"] = plant, generator
        return raw

    def transform(self, raw: Raw, query: GeneratorQuery) -> pl.DataFrame:
        frames = []
        for year in sorted({int(k.split("/")[0]) for k in raw}):
            plants = read_sheet(raw[f"{year}/plant"], "Plant", "Utility ID").select(
                "Plant Code", pl.col("Balancing Authority Code").alias("balancing_authority")
            )
            gens = read_sheet(raw[f"{year}/generator"], "Operable", "Utility ID").join(
                plants, on="Plant Code", how="left"
            )
            frames.append(
                gens.select(
                    pl.lit(year, pl.Int32).alias("year"),
                    _num("Plant Code").cast(pl.Int64).alias("plant_id"),
                    pl.col("Generator ID").alias("generator_id"),
                    pl.col("Plant Name").alias("plant_name"),
                    pl.col("State").alias("state"),
                    "balancing_authority",
                    pl.col("Technology").alias("technology"),
                    pl.col("Prime Mover").alias("prime_mover"),
                    pl.col("Energy Source 1").alias("energy_source"),
                    _num("Nameplate Capacity (MW)").alias("nameplate_mw"),
                    _num("Summer Capacity (MW)").alias("summer_mw"),
                    _num("Winter Capacity (MW)").alias("winter_mw"),
                    _num("Operating Year").cast(pl.Int32).alias("operating_year"),
                    _num("Planned Retirement Year").cast(pl.Int32).alias("retirement_year"),
                    pl.lit("eia").alias("source"),
                    pl.lit("MW").alias("unit"),
                    pl.lit(None, pl.String).alias("currency"),
                    pl.lit(available_utc(year)).cast(pl.Datetime("us", "UTC")).alias("available_utc"),
                )
            )
        if not frames:
            return self.empty()
        df = pl.concat(frames)
        if query.balancing_authorities:
            df = df.filter(pl.col("balancing_authority").is_in(query.balancing_authorities))
        return df
