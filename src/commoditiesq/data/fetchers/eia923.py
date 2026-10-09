"""EIA-923 power plant operations (keyless yearly zip files): fuel receipts and costs.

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
from ..datasets import FuelReceiptsQuery
from ..fetcher import Fetcher, Raw, register

# Recent years live under xls/, older ones under archive/xls/.
URLS = (
    "https://www.eia.gov/electricity/data/eia923/xls/f923_{year}.zip",
    "https://www.eia.gov/electricity/data/eia923/archive/xls/f923_{year}.zip",
)
_ET = ZoneInfo("America/New_York")


def download(year: int) -> bytes | None:
    """The year's main workbook (schedules 2-5) from its zip, or None if EIA has no file yet."""
    for url in URLS:
        body = http.get(url.format(year=year))
        if body is not None:
            zf = zipfile.ZipFile(io.BytesIO(body))
            return zf.read(next(n for n in zf.namelist() if "Schedules_2_3_4_5" in n))
    return None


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


@register
class EiaFuelReceipts(Fetcher[FuelReceiptsQuery]):
    dataset = "fuel_receipts"
    vendor = "eia"
    query_type = FuelReceiptsQuery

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
        df = pl.concat(frames).filter(
            pl.col("month").is_between(date(query.start.year, query.start.month, 1), query.end)
        )
        if query.balancing_authorities:
            df = df.filter(pl.col("balancing_authority").is_in(query.balancing_authorities))
        if query.fuel_groups:
            df = df.filter(pl.col("fuel_group").is_in(query.fuel_groups))
        stamps = [available_utc(m) for m in df["month"]]
        return df.with_columns(
            pl.lit("eia").alias("source"),
            pl.lit("USD/MMBtu").alias("unit"),
            pl.lit("USD").alias("currency"),
            pl.Series("available_utc", stamps, dtype=pl.Datetime("us", "UTC")),
        )
