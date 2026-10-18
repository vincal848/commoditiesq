"""EIA history downloads (keyless XLS files): weekly inventories, the petroleum balance sheet, NYMEX futures.

The EIA API v2 needs a key; these per-series XLS files do not. EIA stopped
publishing NYMEX futures prices in April 2024, so futures_settlements from
EIA ends there (history back to 1983 for CL, 1994 for NG).
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import holidays
import polars as pl

from ...instruments.products import SPECS
from .. import http
from ..datasets import FuturesQuery, InventoryQuery, PetroleumSupplyQuery
from ..fetcher import Fetcher, Raw, register

URL = "https://www.eia.gov/dnav/{area}/hist_xls/{file}.xls"
Report = Literal["gas", "petroleum"]
_ET = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class InventorySeries:
    file: str
    area: Literal["ng", "pet"]
    series: str
    region: str
    unit: str
    report: Report


def _gas(file: str, region: str) -> InventorySeries:
    return InventorySeries(file, "ng", "working_gas", region, "Bcf", "gas")


def _pet(file: str, series: str, region: str = "US") -> InventorySeries:
    return InventorySeries(file, "pet", series, region, "kbbl", "petroleum")


INVENTORY_SERIES: dict[str, InventorySeries] = {
    "working_gas_lower48": _gas("NW2_EPG0_SWO_R48_BCFw", "Lower 48"),
    "working_gas_east": _gas("NW2_EPG0_SWO_R31_BCFw", "East"),
    "working_gas_midwest": _gas("NW2_EPG0_SWO_R32_BCFw", "Midwest"),
    "working_gas_south_central": _gas("NW2_EPG0_SWO_R33_BCFw", "South Central"),
    "working_gas_mountain": _gas("NW2_EPG0_SWO_R34_BCFw", "Mountain"),
    "working_gas_pacific": _gas("NW2_EPG0_SWO_R35_BCFw", "Pacific"),
    "crude_commercial": _pet("WCESTUS1w", "crude_commercial"),
    "crude_cushing": _pet("W_EPC0_SAX_YCUOK_MBBLw", "crude_commercial", "Cushing"),
    "crude_spr": _pet("WCSSTUS1w", "crude_spr"),
    "gasoline": _pet("WGTSTUS1w", "gasoline"),
    "distillate": _pet("WDISTUS1w", "distillate"),
}

# WPSR Table 1 ("U.S. Petroleum Balance Sheet") lines, kb/d, from psw01.xls sheet "Data 2".
PSW01_URL = "https://ir.eia.gov/wpsr/psw01.xls"
SUPPLY_SERIES: dict[str, str] = {
    "crude_production": "WCRFPUS2",
    "crude_transfers": "W_EPC0_TVP_NUS_MBBLD",  # transfers to crude oil supply (NGL, condensate)
    "crude_imports": "WCRIMUS2",
    "crude_exports": "WCREXUS2",
    "crude_stock_change": "W_EPC0_SCG_NUS_MBBLD",
    "crude_commercial_change": "WCESCUS2",
    "crude_spr_change": "WCSSCUS2",
    "crude_adjustment": "WCRAUUS2",  # "unaccounted for crude oil"
    "refinery_crude_input": "WCRRIUS2",
    "other_production": "W_EPP1_YPT_NUS_MBBLD",  # NGL + renewables/oxygenates + processing gain
    "product_imports": "WRPIMUS2",
    "product_exports": "WRPEXUS2",
    "product_stock_change": "WPESCUS2",
    "product_adjustment": "W_EPP0_VUA_NUS_MBBLD",
    "product_transfers": "W_EPC0NG_TVP_NUS_MBBLD",  # the same transfers, leaving product supply
    "products_supplied": "WRPUPUS2",
    "gasoline_supplied": "WGFUPUS2",
    "distillate_supplied": "WDIUPUS2",
    "jet_supplied": "WKJUPUS2",
}

FUTURES_SERIES: dict[str, tuple[str, ...]] = {
    "CL": ("RCLC1d", "RCLC2d", "RCLC3d", "RCLC4d"),
    "NG": ("RNGC1d", "RNGC2d", "RNGC3d", "RNGC4d"),
}
_FUTURES_AREA = {"CL": "pet", "NG": "ng"}


def weekly_release_utc(period_end: date, report: Report) -> datetime:
    """When a weekly report for the week ending Friday `period_end` is public.

    Storage: Thursday 10:30 ET. Petroleum (WPSR): Wednesday 10:30 ET. If a US
    federal holiday falls between Monday and the normal release day, the
    stamp moves to the next day at 12:00 ET, which is never earlier than
    EIA's actual holiday schedule (sometimes later: conservative on purpose).
    """
    normal = period_end + timedelta(days=6 if report == "gas" else 5)
    monday = period_end + timedelta(days=3)
    us = holidays.country_holidays("US", years={monday.year, normal.year})
    delayed = any(monday + timedelta(days=i) in us for i in range((normal - monday).days + 1))
    day, at = (normal + timedelta(days=1), time(12)) if delayed else (normal, time(10, 30))
    return datetime.combine(day, at, _ET).astimezone(UTC)


def _read(body: bytes) -> pl.DataFrame:
    """date, value from an EIA history XLS ('Data 1' sheet, 3 header rows)."""
    sheet = pl.read_excel(body, sheet_name="Data 1", engine="calamine", read_options={"header_row": None})
    first, second = sheet.columns[:2]
    return (
        sheet.slice(3)
        .select(
            pl.col(first).str.slice(0, 10).str.to_date().alias("date"),
            pl.col(second).cast(pl.Float64, strict=False).alias("value"),
        )
        .drop_nulls()
    )


@register
class EiaInventories(Fetcher[InventoryQuery]):
    dataset = "inventories"
    vendor = "eia"
    query_type = InventoryQuery
    publish_lag = timedelta(days=8)  # covers the report delay plus a week of revisions

    def extract(self, query: InventoryQuery) -> Raw:
        unknown = [s for s in query.series if s not in INVENTORY_SERIES]
        if unknown:
            raise ValueError(f"unknown EIA inventory series {unknown}; known: {sorted(INVENTORY_SERIES)}")
        raw = {}
        for name in query.series:
            s = INVENTORY_SERIES[name]
            body = http.get(URL.format(area=s.area, file=s.file))
            if body is not None:
                raw[name] = body
        return raw

    def transform(self, raw: Raw, query: InventoryQuery) -> pl.DataFrame:
        frames = []
        for name, body in raw.items():
            s = INVENTORY_SERIES[name]
            df = _read(body).filter(pl.col("date").is_between(query.start, query.end))
            released = [weekly_release_utc(d, s.report) for d in df["date"]]
            frames.append(
                df.select(
                    pl.col("date").alias("period_end"),
                    pl.lit(s.series).alias("series"),
                    pl.lit(s.region).alias("region"),
                    "value",
                    pl.lit("eia").alias("source"),
                    pl.lit(s.unit).alias("unit"),
                    pl.lit(None, pl.String).alias("currency"),
                    pl.Series("available_utc", released, dtype=pl.Datetime("us", "UTC")),
                )
            )
        return pl.concat(frames) if frames else self.empty()


@register
class EiaPetroleumSupply(Fetcher[PetroleumSupplyQuery]):
    """The weekly US petroleum balance (WPSR Table 1): supply, disposition and EIA's adjustment, kb/d."""

    dataset = "petroleum_supply"
    vendor = "eia"
    query_type = PetroleumSupplyQuery
    publish_lag = timedelta(days=8)

    def extract(self, query: PetroleumSupplyQuery) -> Raw:
        unknown = [s for s in query.series if s not in SUPPLY_SERIES]
        if unknown:
            raise ValueError(f"unknown EIA supply series {unknown}; known: {sorted(SUPPLY_SERIES)}")
        body = http.get(PSW01_URL)
        return {} if body is None else {"psw01": body}

    def transform(self, raw: Raw, query: PetroleumSupplyQuery) -> pl.DataFrame:
        if "psw01" not in raw:
            return self.empty()
        options = {"header_row": None}
        sheet = pl.read_excel(raw["psw01"], sheet_name="Data 2", engine="calamine", read_options=options)
        ids = {sheet[1, c]: c for c in sheet.columns[1:]}
        wanted = query.series or tuple(SUPPLY_SERIES)
        body = sheet.slice(3)
        dates = body[sheet.columns[0]].str.slice(0, 10).str.to_date()
        frames = []
        for name in wanted:
            values = body[ids[SUPPLY_SERIES[name]]].cast(pl.Float64, strict=False)
            frames.append(pl.DataFrame({"period_end": dates, "series": name, "value": values}))
        df = pl.concat(frames).drop_nulls().filter(pl.col("period_end").is_between(query.start, query.end))
        released = [weekly_release_utc(d, "petroleum") for d in df["period_end"]]
        return df.select(
            "period_end",
            "series",
            pl.lit("US").alias("region"),
            "value",
            pl.lit("eia").alias("source"),
            pl.lit("kb/d").alias("unit"),
            pl.lit(None, pl.String).alias("currency"),
            pl.Series("available_utc", released, dtype=pl.Datetime("us", "UTC")),
        ).sort("series", "period_end")


@register
class EiaFutures(Fetcher[FuturesQuery]):
    """NYMEX settlements for contracts 1-4, mapped to contract codes with the M1 calendars.

    available_utc is 17:00 ET on the trade date: settlements are public that
    afternoon, whenever EIA itself republished them.
    """

    dataset = "futures_settlements"
    vendor = "eia"
    query_type = FuturesQuery
    publish_lag = timedelta(days=8)  # EIA republishes these files weekly, not daily

    def extract(self, query: FuturesQuery) -> Raw:
        if not 1 <= query.contracts <= 4:
            raise ValueError("EIA publishes contracts 1-4 only")
        missing = [r for r in query.roots if r not in FUTURES_SERIES]
        if missing:
            raise ValueError(f"no EIA futures series for {missing}; available: {sorted(FUTURES_SERIES)}")
        raw = {}
        for root in query.roots:
            for n in range(1, query.contracts + 1):
                body = http.get(URL.format(area=_FUTURES_AREA[root], file=FUTURES_SERIES[root][n - 1]))
                if body is not None:
                    raw[f"{root}{n}"] = body
        return raw

    def transform(self, raw: Raw, query: FuturesQuery) -> pl.DataFrame:
        rows = []
        for key, body in raw.items():
            root, n = key[:-1], int(key[-1])
            spec = SPECS[root]
            df = _read(body).filter(pl.col("date").is_between(query.start, query.end))
            for trade_date, settle in df.iter_rows():
                c = spec.active(trade_date, n)[n - 1]
                rows.append(
                    {
                        "trade_date": trade_date,
                        "root": root,
                        "contract": c.code,
                        "delivery_start": c.delivery_start,
                        "delivery_end": c.delivery_end,
                        "settle": settle,
                        "volume": None,
                        "open_interest": None,
                        "source": "eia",
                        "unit": spec.price_unit,
                        "currency": "USD",
                        "available_utc": datetime.combine(trade_date, time(17), _ET).astimezone(UTC),
                    }
                )
        if not rows:
            return self.empty()
        return pl.DataFrame(rows, schema=self.empty().schema).sort("trade_date", "delivery_start")
