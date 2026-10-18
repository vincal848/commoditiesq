"""EIA-923 power plant operations (keyless yearly zip files): fuel receipts and costs, generation.

One zip per year holds the monthly survey for every US plant. EIA withholds
delivered costs for most non-regulated plants ('.' in the file), so price is
null for those rows; quantities and heat content are always reported.
"""

import io
import zipfile
from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

import polars as pl

from ...instruments.calendars import shift_month
from .. import http
from ..datasets import FuelReceiptsQuery, GenerationQuery
from ..fetcher import Fetcher, Raw, register

# Recent years live under xls/, older ones under archive/xls/.
URLS = (
    "https://www.eia.gov/electricity/data/eia923/xls/f923_{year}.zip",
    "https://www.eia.gov/electricity/data/eia923/archive/xls/f923_{year}.zip",
)
_ET = ZoneInfo("America/New_York")


def zip_member(urls: tuple[str, ...], contains: str) -> bytes | None:
    """The first zip among `urls` that exists, and its member whose name contains `contains`.

    EIA answers a missing file with an HTML page and status 200, so anything that is not a zip is
    skipped rather than trusted.
    """
    for url in urls:
        body = http.get(url)
        if body is not None and zipfile.is_zipfile(io.BytesIO(body)):
            zf = zipfile.ZipFile(io.BytesIO(body))
            return zf.read(next(n for n in zf.namelist() if contains in n))
    return None


def download(year: int) -> bytes | None:
    """The year's main workbook (schedules 2-5), or None if EIA has no file for that year yet."""
    return zip_member(tuple(u.format(year=year) for u in URLS), "Schedules_2_3_4_5")


def read_sheet(xlsx: bytes, sheet: str, first_header: str) -> pl.DataFrame:
    """A sheet as strings, with the header row found by its first cell (title rows above it vary)."""
    raw = pl.read_excel(xlsx, sheet_name=sheet, engine="calamine", read_options={"header_row": None})
    first = raw[raw.columns[0]].cast(pl.String)
    header = next(i for i, v in enumerate(first) if v is not None and v.strip() == first_header)
    names = [" ".join(str(v).split()) for v in raw.row(header)]
    return raw.slice(header + 1).rename(dict(zip(raw.columns, names, strict=True))).cast(pl.String)


def _num(column: str) -> pl.Expr:
    """Numbers from strings; '.' (withheld) and blanks become null."""
    return pl.col(column).cast(pl.Float64, strict=False)


def available_utc(month: date) -> datetime:
    """Monthly survey data are public by the first day of the third month after (EIA's release lag)."""
    y, m = shift_month(month.year, month.month, 3)
    return datetime.combine(date(y, m, 1), time(), _ET).astimezone(UTC)


def annual_final_utc(year: int) -> datetime:
    """EIA revises a year's monthly survey data until the final annual release, out by
    1 October of the next year (the same date as EIA-860's)."""
    return datetime.combine(date(year + 1, 10, 1), time(), _ET).astimezone(UTC)


def _stamped(df: pl.DataFrame, unit: str, currency: str | None) -> pl.DataFrame:
    stamps = [available_utc(m) for m in df["month"]]
    return df.with_columns(
        pl.lit("eia").alias("source"),
        pl.lit(unit).alias("unit"),
        pl.lit(currency, pl.String).alias("currency"),
        pl.Series("available_utc", stamps, dtype=pl.Datetime("us", "UTC")),
    )


def _in_range(df: pl.DataFrame, start: date, end: date, authorities: tuple[str, ...]) -> pl.DataFrame:
    df = df.filter(pl.col("month").is_between(date(start.year, start.month, 1), end))
    return df.filter(pl.col("balancing_authority").is_in(authorities)) if authorities else df


@register
class EiaFuelReceipts(Fetcher[FuelReceiptsQuery]):
    dataset = "fuel_receipts"
    vendor = "eia"
    query_type = FuelReceiptsQuery

    def is_final(self, query: FuelReceiptsQuery, now: datetime) -> bool:
        return annual_final_utc(query.end.year) <= now

    def extract(self, query: FuelReceiptsQuery) -> Raw:
        raw = {}
        for year in range(query.start.year, query.end.year + 1):
            xlsx = download(year)
            if xlsx is not None:
                raw[str(year)] = xlsx
        return raw

    def transform(self, raw: Raw, query: FuelReceiptsQuery) -> pl.DataFrame:
        frames = []
        for xlsx in raw.values():
            df = read_sheet(xlsx, "Page 5 Fuel Receipts and Costs", "YEAR").select(
                pl.date(_num("YEAR").cast(pl.Int32), _num("MONTH").cast(pl.Int8), 1).alias("month"),
                _num("Plant Id").cast(pl.Int64).alias("plant_id"),
                pl.col("Plant Name").alias("plant_name"),
                pl.col("Plant State").alias("state"),
                pl.col("Balancing Authority Code").alias("balancing_authority"),
                pl.col("ENERGY_SOURCE").alias("energy_source"),
                pl.col("FUEL_GROUP").alias("fuel_group"),
                _num("QUANTITY").alias("quantity"),
                _num("Average Heat Content").alias("heat_content"),
                (_num("FUEL_COST") / 100).alias("price"),  # cents/MMBtu
            )
            frames.append(df)
        if not frames:
            return self.empty()
        df = _in_range(pl.concat(frames), query.start, query.end, query.balancing_authorities)
        if query.fuel_groups:
            df = df.filter(pl.col("fuel_group").is_in(query.fuel_groups))
        return _stamped(df, "USD/MMBtu", "USD")


MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December")  # fmt: skip


@register
class EiaPlantGeneration(Fetcher[GenerationQuery]):
    """EIA-923 page 1, one row per plant, prime mover, fuel and month (the file is one row per year)."""

    dataset = "plant_generation"
    vendor = "eia"
    query_type = GenerationQuery

    def is_final(self, query: GenerationQuery, now: datetime) -> bool:
        return annual_final_utc(query.end.year) <= now

    def extract(self, query: GenerationQuery) -> Raw:
        # ponytail: downloads the same yearly workbook as fuel_receipts; share raw if both are often needed
        raw = {}
        for year in range(query.start.year, query.end.year + 1):
            xlsx = download(year)
            if xlsx is not None:
                raw[str(year)] = xlsx
        return raw

    def transform(self, raw: Raw, query: GenerationQuery) -> pl.DataFrame:
        frames = []
        for xlsx in raw.values():
            page = read_sheet(xlsx, "Page 1 Generation and Fuel Data", "Plant Id")
            keys = page.select(
                _num("Plant Id").cast(pl.Int64).alias("plant_id"),
                pl.col("Plant Name").alias("plant_name"),
                pl.col("Balancing Authority Code").alias("balancing_authority"),
                pl.col("Reported Prime Mover").alias("prime_mover"),
                pl.col("Reported Fuel Type Code").alias("energy_source"),
                _num("YEAR").cast(pl.Int32).alias("year"),
            )
            for m, name in enumerate(MONTH_NAMES, 1):
                frames.append(
                    keys.with_columns(
                        pl.date(pl.col("year"), m, 1).alias("month"),
                        page.select(_num(f"Elec_MMBtu {name}").alias("fuel_mmbtu")).to_series(),
                        page.select(_num(f"Netgen {name}").alias("net_generation_mwh")).to_series(),
                    ).drop("year")
                )
        if not frames:
            return self.empty()
        df = pl.concat(frames).drop_nulls(["fuel_mmbtu", "net_generation_mwh"])
        return _stamped(_in_range(df, query.start, query.end, query.balancing_authorities), "MWh", None)
