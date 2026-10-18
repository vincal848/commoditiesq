"""US ISO power prices through the gridstatus library (optional extra: commoditiesq[iso]).

PJM needs a free API key in gridstatus and is not wired in yet; SPP has no
LMP method in gridstatus. gridstatus is imported only when fetching, so the
transform (and its tests) run without it.
"""

from dataclasses import dataclass
from datetime import time, timedelta

import polars as pl

from ..datasets import LoadQuery, PowerLmpQuery
from ..fetcher import Fetcher, Raw, register

MARKETS = ("DA", "RT", "RT15", "RT5")
_DA = "DAY_AHEAD_HOURLY"
_EAST = {"DA": _DA, "RT": "REAL_TIME_HOURLY", "RT5": "REAL_TIME_5_MIN"}


@dataclass(frozen=True)
class _Iso:
    cls: str  # gridstatus class name
    tz: str  # the ISO's market clock
    markets: dict[str, str]  # canonical -> gridstatus market


ISOS: dict[str, _Iso] = {
    "NYISO": _Iso("NYISO", "America/New_York", _EAST),
    "ISONE": _Iso("ISONE", "America/New_York", _EAST),
    "CAISO": _Iso(
        "CAISO", "America/Los_Angeles", {"DA": _DA, "RT15": "REAL_TIME_15_MIN", "RT5": "REAL_TIME_5_MIN"}
    ),
    # MISO's market clock is Eastern Standard Time all year.
    "MISO": _Iso("MISO", "EST", {"DA": _DA, "RT": "REAL_TIME_HOURLY_FINAL"}),
    "ERCOT": _Iso("Ercot", "America/Chicago", {"DA": _DA}),
}

# Day-ahead results post by early afternoon local time the day before; 18:00 is
# a conservative stamp. Real-time prices post within minutes of the interval.
DA_KNOWN_AT = time(18)
RT_LAG = timedelta(minutes=15)


def _check(query: PowerLmpQuery) -> _Iso:
    if query.market not in MARKETS:
        raise ValueError(f"market must be one of {MARKETS}, got {query.market!r}")
    if query.iso not in ISOS:
        raise ValueError(f"unsupported ISO {query.iso!r}; supported: {sorted(ISOS)}")
    iso = ISOS[query.iso]
    if query.market not in iso.markets:
        raise ValueError(f"{query.market} not available for {query.iso}; available: {sorted(iso.markets)}")
    return iso


@register
class GridstatusLmp(Fetcher[PowerLmpQuery]):
    dataset = "power_lmp"
    vendor = "gridstatus"
    query_type = PowerLmpQuery
    publish_lag = timedelta(days=7)  # real-time prices can be corrected for several days

    def extract(self, query: PowerLmpQuery) -> Raw:
        iso = _check(query)
        import gridstatus  # optional dependency

        client = getattr(gridstatus, iso.cls)()
        end = query.end + timedelta(days=1)
        market = iso.markets[query.market]
        if query.iso == "ERCOT":
            # get_spp(date, end=...) returns the wrong delivery days; ask one day at a time.
            days = [query.start + timedelta(days=i) for i in range((query.end - query.start).days + 1)]
            return {
                f"lmp_{d}": client.get_spp(d, market=market, location_type="Trading Hub")
                .to_csv(index=False)
                .encode()
                for d in days
            }
        if query.locations:
            df = client.get_lmp(query.start, end=end, market=market, locations=list(query.locations))
        else:
            df = client.get_lmp(query.start, end=end, market=market)
        return {"lmp": df.to_csv(index=False).encode()}

    def transform(self, raw: Raw, query: PowerLmpQuery) -> pl.DataFrame:
        iso = _check(query)
        if not raw:
            return self.empty()
        df = pl.concat(pl.read_csv(body, infer_schema=False) for body in raw.values())
        if query.locations:
            df = df.filter(pl.col("Location").is_in(query.locations))

        def stamp(col: str) -> pl.Expr:
            return pl.col(col).str.to_datetime("%Y-%m-%d %H:%M:%S%z").dt.convert_time_zone("UTC")

        def component(col: str) -> pl.Expr:
            return (pl.col(col).cast(pl.Float64) if col in df.columns else pl.lit(None, pl.Float64)).alias(
                col.lower()
            )

        start, end = stamp("Interval Start"), stamp("Interval End")
        if query.market == "DA":
            local_day = start.dt.convert_time_zone(iso.tz).dt.date() - timedelta(days=1)
            available = (
                local_day.dt.combine(DA_KNOWN_AT).dt.replace_time_zone(iso.tz).dt.convert_time_zone("UTC")
            )
        else:
            available = end + RT_LAG
        out = df.select(
            start.alias("ts_utc"),
            pl.lit(query.iso).alias("iso"),
            pl.col("Location").alias("node"),
            pl.lit(query.market).alias("market"),
            (end - start).dt.total_minutes().cast(pl.Int32).alias("interval_minutes"),
            pl.col("LMP" if "LMP" in df.columns else "SPP").cast(pl.Float64).alias("lmp"),
            component("Energy"),
            component("Congestion"),
            component("Loss"),
            pl.lit("gridstatus").alias("source"),
            pl.lit("USD/MWh").alias("unit"),
            pl.lit("USD").alias("currency"),
            available.alias("available_utc"),
        )
        local_date = pl.col("ts_utc").dt.convert_time_zone(iso.tz).dt.date()
        return (
            out.with_columns(pl.col("ts_utc", "available_utc").dt.cast_time_unit("us"))
            .filter(local_date.is_between(query.start, query.end))
            .sort("node", "ts_utc")
        )


LOAD_LAG = timedelta(minutes=15)  # real-time load posts within minutes of the interval's end
_TIME_COLUMNS = ("Time", "Interval Start", "Interval End")


@register
class GridstatusLoad(Fetcher[LoadQuery]):
    """ISO load. Wide gridstatus output (one column per zone, plus 'Load') becomes long rows;
    the ISO-wide 'Load' column is labelled TOTAL."""

    dataset = "load"
    vendor = "gridstatus"
    query_type = LoadQuery
    publish_lag = timedelta(days=7)

    def extract(self, query: LoadQuery) -> Raw:
        if query.iso not in ISOS:
            raise ValueError(f"unsupported ISO {query.iso!r}; supported: {sorted(ISOS)}")
        import gridstatus  # optional dependency

        client = getattr(gridstatus, ISOS[query.iso].cls)()
        df = client.get_load(query.start, end=query.end + timedelta(days=1))
        return {"load": df.to_csv(index=False).encode()}

    def transform(self, raw: Raw, query: LoadQuery) -> pl.DataFrame:
        if query.iso not in ISOS:
            raise ValueError(f"unsupported ISO {query.iso!r}; supported: {sorted(ISOS)}")
        if not raw:
            return self.empty()
        df = pl.concat(pl.read_csv(body, infer_schema=False) for body in raw.values())
        time_col = "Interval Start" if "Interval Start" in df.columns else "Time"
        zones = [c for c in df.columns if c not in _TIME_COLUMNS]

        def stamp(col: str) -> pl.Expr:
            return pl.col(col).str.to_datetime("%Y-%m-%d %H:%M:%S%z").dt.convert_time_zone("UTC")

        if "Interval End" in df.columns:
            end = stamp("Interval End")
        else:  # no end column: intervals are the spacing of the timestamps
            starts = df.select(stamp(time_col)).to_series().unique().sort()
            step = starts.diff().drop_nulls().min() if starts.len() > 1 else timedelta(hours=1)
            end = stamp(time_col) + pl.lit(step)
        long = (
            df.select(time_col, *zones, end.alias("_end"))
            .unpivot(index=[time_col, "_end"], variable_name="zone", value_name="load_mw")
            .with_columns(
                stamp(time_col).alias("ts_utc"),
                pl.col("zone").replace({"Load": "TOTAL"}),
                pl.col("load_mw").cast(pl.Float64, strict=False),
            )
            .drop_nulls("load_mw")
        )
        if query.zones:
            long = long.filter(pl.col("zone").is_in(query.zones))
        local_date = pl.col("ts_utc").dt.convert_time_zone(ISOS[query.iso].tz).dt.date()
        return (
            long.filter(local_date.is_between(query.start, query.end))
            .select(
                pl.col("ts_utc").dt.cast_time_unit("us"),
                pl.lit(query.iso).alias("iso"),
                "zone",
                "load_mw",
                pl.lit("gridstatus").alias("source"),
                pl.lit("MW").alias("unit"),
                pl.lit(None, pl.String).alias("currency"),
                (pl.col("_end") + LOAD_LAG).dt.cast_time_unit("us").alias("available_utc"),
            )
            .sort("zone", "ts_utc")
        )
