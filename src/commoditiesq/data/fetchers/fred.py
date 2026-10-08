"""FRED (St. Louis Fed): EIA daily spot prices, keyless via fredgraph CSV."""

from datetime import timedelta

import polars as pl

from .. import http
from ..datasets import SpotQuery
from ..fetcher import Fetcher, Raw, register

# location -> (FRED series id, unit). All are EIA spot assessments mirrored by FRED.
SERIES: dict[str, tuple[str, str]] = {
    "WTI Cushing": ("DCOILWTICO", "USD/bbl"),
    "Brent": ("DCOILBRENTEU", "USD/bbl"),
    "Henry Hub": ("DHHNGSP", "USD/MMBtu"),
    "NY Harbor ULSD": ("DDFUELNYH", "USD/gal"),
    "NY Harbor heating oil": ("DHOILNYH", "USD/gal"),
    "NY Harbor gasoline": ("DGASNYH", "USD/gal"),
}

# EIA publishes daily spot prices in weekly batches, so a price is not public
# the day it is assessed. A week is a conservative point-in-time lag.
AVAILABLE_LAG = timedelta(days=7)


@register
class FredSpot(Fetcher[SpotQuery]):
    dataset = "spot_prices"
    vendor = "fred"
    query_type = SpotQuery
    publish_lag = AVAILABLE_LAG + timedelta(days=1)

    def extract(self, query: SpotQuery) -> Raw:
        raw = {}
        for loc in query.locations:
            if loc not in SERIES:
                raise ValueError(f"unknown FRED spot location {loc!r}; known: {sorted(SERIES)}")
            body = http.get(
                "https://fred.stlouisfed.org/graph/fredgraph.csv",
                {"id": SERIES[loc][0], "cosd": query.start.isoformat(), "coed": query.end.isoformat()},
            )
            if body is not None:
                raw[loc] = body
        return raw

    def transform(self, raw: Raw, query: SpotQuery) -> pl.DataFrame:
        frames = []
        for loc, body in raw.items():
            series_id, unit = SERIES[loc]
            df = pl.read_csv(body, infer_schema=False)
            frames.append(
                df.select(
                    pl.col("observation_date").str.to_date().cast(pl.Datetime("us", "UTC")).alias("ts_utc"),
                    pl.lit(loc).alias("location"),
                    # Market holidays come through as blanks (or "." in older files).
                    pl.col(series_id).cast(pl.Float64, strict=False).alias("price"),
                    pl.lit("fred").alias("source"),
                    pl.lit(unit).alias("unit"),
                    pl.lit("USD").alias("currency"),
                )
                .drop_nulls("price")
                .filter(pl.col("ts_utc").dt.date().is_between(query.start, query.end))
                .with_columns((pl.col("ts_utc") + AVAILABLE_LAG).alias("available_utc"))
            )
        return pl.concat(frames) if frames else self.empty()
