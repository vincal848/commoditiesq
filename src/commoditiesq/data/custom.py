"""Bring your own data: put any frame, file or vendor behind the library's datasets.

Everything above the data layer reads one schema per dataset (core/schemas.py), so data from
Bloomberg, Refinitiv, CME DataMine, an internal database or a spreadsheet works everywhere once
it has that shape. Three entry points:

    conform(frame, dataset, ...)       rename, cast and stamp a frame into the dataset's schema;
    read_files(paths, dataset, ...)    the same for CSV, Parquet or Excel files (globs allowed);
    register_source(dataset, vendor, load)
                                       make a function a vendor, so cq.get(dataset, vendor, ...)
                                       calls it (with the cache, validation and point-in-time
                                       checks every vendor gets).

Point in time: every row needs available_utc, when the value became known. Pass the column
that holds it, a lag after the row's own time (`available=timedelta(hours=1)`), or a local
clock time on the row's date (`available_time=time(17, 30), tz="America/New_York"` for a
settlement published at 17:30 ET). Nothing is guessed: without one of these, conform raises.

Futures without delivery dates get them from the contract code (instruments.parse_ticker reads
CME, Bloomberg and Refinitiv codes); register a ContractSpec for products the library does not
list (instruments.register_spec).
"""

import glob
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import polars as pl

from ..core.schemas import PROVENANCE, SCHEMAS, validate
from ..instruments.products import SPECS
from ..instruments.tickers import parse_ticker
from .datasets import Query
from .fetcher import _REGISTRY, Fetcher, Raw

Available = str | timedelta | None
_USER: set[tuple[str, str]] = set()  # vendors added by register_source


def _time_column(dataset: str) -> str:
    """The dataset's own time: its first date or datetime column (trade_date, ts_utc, ...)."""
    for name, dtype in SCHEMAS[dataset].items():
        if name in PROVENANCE:
            continue
        if isinstance(dtype, pl.Date | pl.Datetime):
            return name
    raise ValueError(f"{dataset} has no time column")


def _to_utc(s: pl.Series, tz: str) -> pl.Series:
    if s.dtype == pl.String:
        s = s.str.to_datetime(time_unit="us")
    elif s.dtype == pl.Date:
        s = s.cast(pl.Datetime("us"))
    if not isinstance(s.dtype, pl.Datetime):
        raise ValueError(f"{s.name}: cannot read {s.dtype} as a time")
    if s.dtype.time_zone is None:
        s = s.dt.replace_time_zone(tz)
    return s.dt.convert_time_zone("UTC").dt.cast_time_unit("us")


def _to_date(s: pl.Series) -> pl.Series:
    if s.dtype == pl.String:
        return s.str.to_date()
    if isinstance(s.dtype, pl.Datetime):
        return s.dt.date()
    return s.cast(pl.Date)


def conform(
    frame: pl.DataFrame,
    dataset: str,
    *,
    rename: Mapping[str, str] | None = None,
    source: str = "user",
    unit: str | None = None,
    currency: str | None = None,
    available: Available = None,
    available_time: time | None = None,
    tz: str = "UTC",
    constants: Mapping[str, Any] | None = None,
    fill_null: Sequence[str] = (),
    asof: date | None = None,
) -> pl.DataFrame:
    """`frame` in `dataset`'s schema, validated.

    rename: {your column: schema column}. constants: columns to set to one value (e.g.
    {"root": "CL"}). fill_null: schema columns you do not have, set to null (volume,
    open_interest). Naive times are read in `tz`. unit, currency and source fill the
    provenance columns when the frame has none. For futures_settlements, delivery_start and
    delivery_end come from each contract code when missing (and root, when no constant is
    given); `asof` resolves one-digit years in codes ("CLZ4").
    """
    if dataset not in SCHEMAS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {sorted(SCHEMAS)}")
    schema = SCHEMAS[dataset]
    out = frame.rename(dict(rename or {}))
    for name, value in (constants or {}).items():
        out = out.with_columns(pl.lit(value).alias(name))
    for name, value in (("source", source), ("unit", unit), ("currency", currency)):
        if name not in out.columns:
            out = out.with_columns(pl.lit(value, pl.String).alias(name))
    if dataset == "futures_settlements":
        out = _with_delivery(out, asof)
    if dataset == "option_settlements":
        out = _option_fields(out, asof)
    for name in fill_null:
        if name not in schema:
            raise ValueError(f"{name!r} is not a {dataset} column")
        if name not in out.columns:
            out = out.with_columns(pl.lit(None, schema[name]).alias(name))

    # Types: times to UTC, dates to dates, the rest cast strictly.
    for name, dtype in schema.items():
        if name not in out.columns or name == "available_utc":
            continue
        if isinstance(dtype, pl.Datetime):
            out = out.with_columns(_to_utc(out[name], tz).alias(name))
        elif isinstance(dtype, pl.Date):
            out = out.with_columns(_to_date(out[name]).alias(name))
        elif out.schema[name] != dtype:
            out = out.with_columns(pl.col(name).cast(dtype, strict=True))

    out = out.with_columns(_available(out, dataset, available, available_time, tz).alias("available_utc"))
    extra = [c for c in out.columns if c not in schema]
    return validate(out.drop(extra), dataset)


def _available(
    frame: pl.DataFrame, dataset: str, available: Available, at: time | None, tz: str
) -> pl.Series:
    given = sum(x is not None for x in (available, at))
    if given != 1:
        if given == 0 and "available_utc" in frame.columns:
            return _to_utc(frame["available_utc"], tz)
        raise ValueError(
            "say when each row became known: available= (a column, or a lag after the row's time) "
            "or available_time= (a clock time on the row's date, in tz)"
        )
    if isinstance(available, str):
        return _to_utc(frame[available], tz)
    t = frame[_time_column(dataset)]
    if at is not None:
        zone = ZoneInfo(tz)
        days = _to_date(t).to_list()
        stamps = [None if d is None else datetime.combine(d, at, zone).astimezone(UTC) for d in days]
        return pl.Series(stamps, dtype=pl.Datetime("us", "UTC"))
    assert isinstance(available, timedelta)
    if t.dtype == pl.Date:
        # A date-only row is known at the end of its day at the earliest; the lag runs from there.
        ends = _to_utc(t, tz) + timedelta(days=1)
        return ends + available
    return t + available


def _with_delivery(frame: pl.DataFrame, asof: date | None) -> pl.DataFrame:
    """Root, delivery dates and the library's contract code from each row's contract ticker.
    One-digit years resolve against `asof`, else against the row's own trade date (so "CLZ4"
    in a 2014 export is December 2014)."""
    need = [c for c in ("root", "delivery_start", "delivery_end") if c not in frame.columns]
    if "contract" not in frame.columns:
        if need:
            raise ValueError(f"futures_settlements needs {need} or a contract column to derive them from")
        return frame
    by_row = asof is None and "trade_date" in frame.columns
    keyed = frame.with_columns(
        (_to_date(frame["trade_date"]) if by_row else pl.lit(asof, pl.Date)).alias("_ref")
    )
    rows = []
    for code, ref in keyed.select("contract", "_ref").unique().iter_rows():
        t = parse_ticker(code, asof=ref)
        if t.year is None or t.month is None:
            raise ValueError(f"{code!r} is a generic (rolling) ticker, not a contract")
        if t.root not in SPECS:
            raise ValueError(f"no contract spec for {t.root!r}: register one (instruments.register_spec)")
        k = SPECS[t.root].contract(t.year, t.month)
        rows.append({"contract": code, "_ref": ref, "_root": t.root, "_code": k.code,
                     "_ds": k.delivery_start, "_de": k.delivery_end})  # fmt: skip
    table = pl.DataFrame(rows, schema={"contract": pl.String, "_ref": pl.Date, "_root": pl.String,
                                       "_code": pl.String, "_ds": pl.Date, "_de": pl.Date})  # fmt: skip
    out = keyed.join(table, on=["contract", "_ref"], how="left", nulls_equal=True)
    fills = {"root": "_root", "delivery_start": "_ds", "delivery_end": "_de"}
    out = out.with_columns(*(pl.col(fills[c]).alias(c) for c in need))
    # Contracts are named the library's way (CLZ24), whatever the vendor's ticker.
    return out.with_columns(pl.col("_code").alias("contract")).drop("_ref", "_root", "_code", "_ds", "_de")


_KINDS = {"c": "call", "call": "call", "p": "put", "put": "put"}


def _option_fields(frame: pl.DataFrame, asof: date | None) -> pl.DataFrame:
    """kind as "call"/"put" (from C/P, Call/Put, ...), and root and the library's code for the
    underlying futures ticker."""
    out = frame
    if "kind" in out.columns:
        raw = out["kind"].cast(pl.String).str.strip_chars().str.to_lowercase()
        bad = sorted(set(raw.drop_nulls().to_list()) - set(_KINDS))
        if bad:
            raise ValueError(f"option kind must be call or put (C/P), got {bad}")
        out = out.with_columns(raw.replace_strict(_KINDS, default=None).alias("kind"))
    if "underlying" in out.columns:
        by_row = asof is None and "trade_date" in out.columns
        refs = _to_date(out["trade_date"]).to_list() if by_row else [asof] * out.height
        parsed = [parse_ticker(c, asof=r) for c, r in zip(out["underlying"].to_list(), refs, strict=True)]
        out = out.with_columns(pl.Series("underlying", [t.code for t in parsed], dtype=pl.String))
        if "root" not in out.columns:
            out = out.with_columns(pl.Series("root", [t.root for t in parsed], dtype=pl.String))
    return out


def read_files(
    paths: str | Path | Sequence[str | Path],
    dataset: str,
    *,
    reader: Literal["csv", "parquet", "excel"] | None = None,
    read_options: Mapping[str, Any] | None = None,
    **conform_args: Any,
) -> pl.DataFrame:
    """Read files (glob patterns allowed) and conform them: one frame in `dataset`'s schema.
    The reader is taken from the extension unless given; read_options go to polars."""
    items = [paths] if isinstance(paths, str | Path) else list(paths)
    files = sorted({Path(p) for item in items for p in (glob.glob(str(item)) or [str(item)])})
    if not files:
        raise FileNotFoundError(f"no files match {paths}")
    frames = []
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f)
        kind = reader or {".csv": "csv", ".gz": "csv", ".parquet": "parquet", ".xlsx": "excel"}.get(f.suffix)
        opts = dict(read_options or {})
        if kind == "csv":
            frames.append(pl.read_csv(f, **opts))
        elif kind == "parquet":
            frames.append(pl.read_parquet(f, **opts))
        elif kind == "excel":
            frames.append(pl.read_excel(f, **opts))
        else:
            raise ValueError(f"no reader for {f.name}: pass reader=")
    return conform(pl.concat(frames, how="diagonal_relaxed"), dataset, **conform_args)


def _query_type(dataset: str) -> type[Query]:
    types = {cls.query_type for (d, _), cls in _REGISTRY.items() if d == dataset}
    if len(types) != 1:
        raise ValueError(
            f"pass query_type= for {dataset!r} (vendors use {sorted(t.__name__ for t in types)})"
        )
    return types.pop()


def register_source(
    dataset: str,
    vendor: str,
    load: Callable[[Any], pl.DataFrame],
    *,
    query_type: type[Query] | None = None,
    publish_lag: timedelta = timedelta(days=1),
    cache: bool = True,
    replace: bool = False,
) -> None:
    """Make `load(query) -> frame` the `vendor` for `dataset`: cq.get(dataset, vendor, start=...,
    end=..., ...) then calls it with the dataset's query (FuturesQuery for futures_settlements:
    start, end, roots, contracts) and validates what it returns. Return conform(...)'d frames.

    publish_lag: how long after a day the source stops revising it (cached only after that).
    cache=False never caches (licensed data that must stay in your own systems). The rows of
    the query window are kept; the load may return more."""
    if dataset not in SCHEMAS:
        raise ValueError(f"unknown dataset {dataset!r}")
    key = (dataset, vendor)
    if key in _REGISTRY and not replace:
        raise ValueError(f"{vendor!r} already serves {dataset!r} (replace=True to swap it)")
    if key in _REGISTRY and key not in _USER:
        raise ValueError(f"{vendor!r} for {dataset!r} is built in; register under another vendor name")
    qtype = query_type or _query_type(dataset)
    time_col = _time_column(dataset)
    lag, cacheable = publish_lag, cache

    class _Source(Fetcher[Any]):
        query_type = qtype
        publish_lag = lag

        def extract(self, query: Any) -> Raw:
            frame = validate(load(query), dataset)
            buf = frame.write_ipc(None)
            return {"frame": buf.getvalue()}

        def transform(self, raw: Raw, query: Any) -> pl.DataFrame:
            frame = pl.read_ipc(raw["frame"])
            t = pl.col(time_col)
            day = t.dt.date() if isinstance(SCHEMAS[dataset][time_col], pl.Datetime) else t
            return frame.filter(day.is_between(query.start, query.end))

        def is_final(self, query: Any, now: datetime) -> bool:
            return cacheable and super().is_final(query, now)

    _Source.dataset = dataset
    _Source.vendor = vendor
    _Source.__name__ = f"Source_{dataset}_{vendor}"
    _REGISTRY[key] = _Source
    _USER.add(key)


def unregister_source(dataset: str, vendor: str) -> None:
    """Remove a vendor added with register_source (built-in vendors stay)."""
    key = (dataset, vendor)
    if key in _REGISTRY and key not in _USER:
        raise ValueError(f"{vendor!r} for {dataset!r} is built in, not a registered source")
    _REGISTRY.pop(key, None)
    _USER.discard(key)
