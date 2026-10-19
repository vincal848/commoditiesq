"""LSEG Datastream futures settlements from WRDS exports (licensed; read from local files).

WRDS serves Datastream futures (library tr_ds_fut) under its own license, so the rows are
never fetched or cached by this package: export them with the WRDS "Future Contracts" query
(fields dsmnem, date_, settlement, volume, openinterest, lasttrddate; CSV, optionally gzip)
and put the files in a folder named by $CQ_DATASTREAM_DIR, or in datastream/ under the data
home. Files are picked up by their Datastream root at the start of the name (ncl_*.csv.gz).

A Datastream mnemonic is ROOT + MMYY of the delivery month (NCL0609 is June 2009 WTI). The
nearest `contracts` contracts still trading are kept for each date, as for the EIA vendor, and
contract codes and delivery dates come from this package's contract specs. WRDS repeats some
contract-days; repeats are dropped.
"""

import gzip
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from ...instruments.contract import Contract
from ...instruments.products import SPECS
from ..cache import get_data_home
from ..datasets import FuturesQuery
from ..fetcher import Fetcher, Raw, register

ENV_VAR = "CQ_DATASTREAM_DIR"
# commoditiesq root -> Datastream mnemonic root
ROOTS = {"CL": "NCL", "BZ": "LLC", "NG": "NNG", "HO": "NHO", "RB": "NRB"}
_ET = ZoneInfo("America/New_York")


def export_dir() -> Path:
    return Path(os.environ.get(ENV_VAR) or get_data_home() / "datastream")


def delivery(mnemonic: str) -> tuple[int, int]:
    """(year, month) of a Datastream futures mnemonic such as NCL0609."""
    mm, yy = int(mnemonic[-4:-2]), int(mnemonic[-2:])
    if not 1 <= mm <= 12:
        raise ValueError(f"not a ROOT+MMYY futures mnemonic: {mnemonic!r}")
    return (1900 + yy if yy >= 80 else 2000 + yy), mm


@register
class DatastreamFutures(Fetcher[FuturesQuery]):
    """available_utc is 17:00 ET on the trade date, after the NYMEX and ICE settlements."""

    dataset = "futures_settlements"
    vendor = "datastream"
    query_type = FuturesQuery

    def is_final(self, query: FuturesQuery, now: datetime) -> bool:
        return False  # licensed rows stay in the user's own export folder, never in the cache

    def extract(self, query: FuturesQuery) -> Raw:
        missing = [r for r in query.roots if r not in ROOTS]
        if missing:
            raise ValueError(f"no Datastream root known for {missing}; known: {sorted(ROOTS)}")
        folder = export_dir()
        if not folder.is_dir():
            raise FileNotFoundError(f"no Datastream export folder at {folder}; set ${ENV_VAR}")
        raw = {}
        for root in query.roots:
            files = sorted(p for p in folder.iterdir() if p.name.lower().startswith(ROOTS[root].lower()))
            if not files:
                raise FileNotFoundError(f"no {ROOTS[root]} export in {folder}")
            for path in files:
                raw[f"{root}/{path.name}"] = path.read_bytes()
        return raw

    def transform(self, raw: Raw, query: FuturesQuery) -> pl.DataFrame:
        frames = []
        for key, body in raw.items():
            root = key.split("/")[0]
            data = gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body
            df = pl.read_csv(data, infer_schema=False)
            df = df.rename({c: c.lower() for c in df.columns})
            need = {"dsmnem", "date_", "settlement"}
            if not need <= set(df.columns):
                raise ValueError(f"{key}: a Datastream export needs columns {sorted(need)}")
            frames.append(
                df.select(
                    pl.lit(root).alias("root"),
                    pl.col("dsmnem").alias("mnemonic"),
                    pl.col("date_").str.to_date("%Y-%m-%d").alias("trade_date"),
                    pl.col("settlement").cast(pl.Float64, strict=False).alias("settle"),
                    *(
                        pl.col(src).cast(pl.Float64, strict=False).round(0).cast(pl.Int64).alias(dst)
                        if src in df.columns
                        else pl.lit(None, pl.Int64).alias(dst)
                        for src, dst in (("volume", "volume"), ("openinterest", "open_interest"))
                    ),
                )
            )
        if not frames:
            return self.empty()
        rows = (
            pl.concat(frames)
            .filter(
                pl.col("root").is_in(query.roots) & pl.col("trade_date").is_between(query.start, query.end)
            )
            .drop_nulls("settle")
            .unique(subset=["mnemonic", "trade_date"], keep="first", maintain_order=True)
        )
        out = []
        for (root,), group in rows.group_by("root"):
            spec = SPECS[root]
            contracts: dict[str, Contract] = {}
            for m in group["mnemonic"].unique().to_list():
                year, month = delivery(m)
                contracts[m] = spec.contract(year, month)

            def attr(name: str, contracts: dict[str, Contract] = contracts) -> pl.Expr:
                return pl.col("mnemonic").replace_strict({m: getattr(c, name) for m, c in contracts.items()})

            g = group.with_columns(
                attr("code").alias("contract"),
                attr("delivery_start").alias("delivery_start"),
                attr("delivery_end").alias("delivery_end"),
                attr("expiry").alias("expiry"),
            )
            # The nearest `contracts` still trading on each date (a settle after expiry is dropped).
            g = (
                g.filter(pl.col("trade_date") <= pl.col("expiry"))
                .sort("trade_date", "delivery_start")
                .with_columns(pl.col("delivery_start").rank("ordinal").over("trade_date").alias("n"))
                .filter(pl.col("n") <= query.contracts)
            )
            out.append(
                g.select(
                    "trade_date",
                    "root",
                    "contract",
                    "delivery_start",
                    "delivery_end",
                    "settle",
                    "volume",
                    "open_interest",
                    pl.lit("datastream").alias("source"),
                    pl.lit(spec.price_unit).alias("unit"),
                    pl.lit("USD").alias("currency"),
                    pl.col("trade_date")
                    .dt.combine(pl.time(17))
                    .dt.replace_time_zone(str(_ET))
                    .dt.convert_time_zone("UTC")
                    .alias("available_utc"),
                )
            )
        if not out:
            return self.empty()
        return pl.concat(out).cast(self.empty().schema).sort("root", "trade_date", "delivery_start")
