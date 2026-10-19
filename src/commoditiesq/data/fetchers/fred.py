"""FRED (St. Louis Fed): EIA daily spot prices, keyless via fredgraph CSV."""

from datetime import timedelta

import polars as pl

from .. import http
from ..datasets import FxQuery, RateQuery, SpotQuery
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


# name -> FRED series id. Daily, in percent; the 3-month bill is on a bank-discount basis.
RATE_SERIES: dict[str, str] = {
    "tbill_3m": "DTB3",
    "sofr": "SOFR",
    "fed_funds": "DFF",
    # Treasury constant-maturity yields (bond-equivalent basis), the inputs of DiscountCurve.from_treasury
    "cmt_1m": "DGS1MO",
    "cmt_3m": "DGS3MO",
    "cmt_6m": "DGS6MO",
    "cmt_1y": "DGS1",
    "cmt_2y": "DGS2",
    "cmt_3y": "DGS3",
    "cmt_5y": "DGS5",
    "cmt_7y": "DGS7",
    "cmt_10y": "DGS10",
    "cmt_20y": "DGS20",
    "cmt_30y": "DGS30",
}


@register
class FredRates(Fetcher[RateQuery]):
    """Short-term US rates from FRED, keyless. Public the next business day; stamped a day late."""

    dataset = "interest_rates"
    vendor = "fred"
    query_type = RateQuery
    publish_lag = timedelta(days=2)

    def extract(self, query: RateQuery) -> Raw:
        raw = {}
        for name in query.series:
            if name not in RATE_SERIES:
                raise ValueError(f"unknown FRED rate series {name!r}; known: {sorted(RATE_SERIES)}")
            body = http.get(
                "https://fred.stlouisfed.org/graph/fredgraph.csv",
                {"id": RATE_SERIES[name], "cosd": query.start.isoformat(), "coed": query.end.isoformat()},
            )
            if body is not None:
                raw[name] = body
        return raw

    def transform(self, raw: Raw, query: RateQuery) -> pl.DataFrame:
        frames = []
        for name, body in raw.items():
            df = pl.read_csv(body, infer_schema=False)
            frames.append(
                df.select(
                    pl.col("observation_date").str.to_date().cast(pl.Datetime("us", "UTC")).alias("ts_utc"),
                    pl.lit(name).alias("series"),
                    (pl.col(RATE_SERIES[name]).cast(pl.Float64, strict=False) / 100).alias("rate"),
                    pl.lit("fred").alias("source"),
                    pl.lit("decimal").alias("unit"),
                    pl.lit(None, pl.String).alias("currency"),
                )
                .drop_nulls("rate")
                .filter(pl.col("ts_utc").dt.date().is_between(query.start, query.end))
                .with_columns((pl.col("ts_utc") + timedelta(days=1)).alias("available_utc"))
            )
        return pl.concat(frames) if frames else self.empty()


# currency -> (FRED series, True if the series is quoted as USD per unit, False if units per USD)
FX_SERIES: dict[str, tuple[str, bool]] = {
    "EUR": ("DEXUSEU", True),
    "GBP": ("DEXUSUK", True),
    "AUD": ("DEXUSAL", True),
    "JPY": ("DEXJPUS", False),
    "CAD": ("DEXCAUS", False),
    "CHF": ("DEXSZUS", False),
    "CNY": ("DEXCHUS", False),
    "NOK": ("DEXNOUS", False),
}


@register
class FredFx(Fetcher[FxQuery]):
    """Daily FX from FRED (Federal Reserve H.10 noon buying rates), keyless, as USD per unit.
    H.10 is published weekly, so rows are stamped a week late, like the EIA spot prices."""

    dataset = "fx_rates"
    vendor = "fred"
    query_type = FxQuery
    publish_lag = AVAILABLE_LAG + timedelta(days=1)

    def extract(self, query: FxQuery) -> Raw:
        raw = {}
        for ccy in query.currencies:
            if ccy not in FX_SERIES:
                raise ValueError(f"no FRED FX series for {ccy!r}; known: {sorted(FX_SERIES)}")
            body = http.get(
                "https://fred.stlouisfed.org/graph/fredgraph.csv",
                {"id": FX_SERIES[ccy][0], "cosd": query.start.isoformat(), "coed": query.end.isoformat()},
            )
            if body is not None:
                raw[ccy] = body
        return raw

    def transform(self, raw: Raw, query: FxQuery) -> pl.DataFrame:
        frames = []
        for ccy, body in raw.items():
            series, usd_per_unit = FX_SERIES[ccy]
            quote = pl.col(series).cast(pl.Float64, strict=False)
            frames.append(
                pl.read_csv(body, infer_schema=False)
                .select(
                    pl.col("observation_date").str.to_date().cast(pl.Datetime("us", "UTC")).alias("ts_utc"),
                    pl.lit(ccy).alias("base"),
                    (quote if usd_per_unit else 1.0 / quote).alias("usd_per_unit"),
                    pl.lit("fred").alias("source"),
                    pl.lit(f"USD/{ccy}").alias("unit"),
                    pl.lit("USD").alias("currency"),
                )
                .drop_nulls("usd_per_unit")
                .filter(pl.col("ts_utc").dt.date().is_between(query.start, query.end))
                .with_columns((pl.col("ts_utc") + AVAILABLE_LAG).alias("available_utc"))
            )
        return pl.concat(frames) if frames else self.empty()
