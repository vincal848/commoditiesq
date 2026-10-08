"""kdb+/q interop through PyKX (optional extra: commoditiesq[kdb]).

Frames cross as Arrow, so conversion is cheap. q has no time zones and no
separate null string, so on the way back:
- naive timestamps in *_utc columns (or the dataset's UTC columns) are UTC;
- empty strings and float NaN (q's 0n) come back as null (NaN via
  pl.from_pandas, which maps NaN to null).
Works in PyKX's unlicensed mode, which covers conversions and IPC.

Importing PyKX normally swaps NumPy's process-wide memory allocator for q's,
and freeing large NumPy arrays afterwards crashed the process (seen on
Windows). This module turns that off (PYKX_NO_ALLOCATOR) unless you set it
yourself before PyKX is first imported.
"""

import os
from typing import Any, Protocol

import polars as pl

from ..core.schemas import SCHEMAS, validate


class QConnection(Protocol):
    """Anything callable like pykx.SyncQConnection or pykx.q: conn(expr, *args)."""

    def __call__(self, expr: str, *args: Any) -> Any: ...


def _pykx() -> Any:
    os.environ.setdefault("PYKX_NO_ALLOCATOR", "true")
    import pykx  # optional dependency

    return pykx


def to_q(frame: pl.DataFrame) -> Any:
    """A Polars frame as a q table. Zoned timestamps are sent as naive UTC."""
    kx = _pykx()
    zoned = [c for c, t in frame.schema.items() if isinstance(t, pl.Datetime) and t.time_zone is not None]
    naive = frame.with_columns(
        pl.col(c).dt.convert_time_zone("UTC").dt.replace_time_zone(None) for c in zoned
    )
    return kx.toq(naive.to_arrow())


def _restore(frame: pl.DataFrame, target: pl.Schema | None) -> pl.DataFrame:
    exprs = []
    for name, dtype in frame.schema.items():
        want = target.get(name) if target is not None else None
        col = pl.col(name)
        if dtype == pl.String:
            exprs.append(pl.when(col == "").then(None).otherwise(col).alias(name))
        elif (
            isinstance(dtype, pl.Datetime)
            and dtype.time_zone is None
            and (name.endswith("_utc") or (isinstance(want, pl.Datetime) and want.time_zone == "UTC"))
        ):
            exprs.append(col.dt.cast_time_unit("us").dt.replace_time_zone("UTC").alias(name))
        else:
            exprs.append(col)
    out = frame.select(exprs)
    if target is not None:
        out = out.with_columns(pl.col(n).cast(t) for n, t in target.items() if n in out.columns)
    return out


def _to_polars(table: Any) -> pl.DataFrame:
    # PyKX's own .pa() fails on q date columns (it goes through pandas, where they
    # arrive as an object column of numpy datetime64[D]); turn those into dates first.
    import numpy as np
    import pandas as pd

    # Deep copy: PyKX's arrays can be views of q-owned memory, which q frees with
    # the table; a frame still pointing there corrupts the heap later (a hard crash).
    pdf = table.pd().copy(deep=True)
    for col in pdf.columns:
        if pdf[col].dtype == object and len(pdf[col]) and isinstance(pdf[col].iloc[0], np.datetime64):
            pdf[col] = pd.to_datetime(pdf[col]).dt.date
    return pl.from_pandas(pdf)


def from_q(table: Any, dataset: str | None = None) -> pl.DataFrame:
    """A q table as a Polars frame; with `dataset`, cast to and validated against its canonical schema."""
    frame = _to_polars(table)
    if dataset is None:
        return _restore(frame, None)
    return validate(_restore(frame, SCHEMAS[dataset]), dataset)


def to_kdb(conn: QConnection, frame: pl.DataFrame, table: str) -> None:
    """Set `table` on the q process behind `conn` to `frame` (replacing any existing table)."""
    conn("{x set y}", _pykx().SymbolAtom(table), to_q(frame))


def from_kdb(conn: QConnection, query: str, dataset: str | None = None) -> pl.DataFrame:
    """Run a q query (e.g. 'select from lmp where node=`N.Y.C.') and return the result as a frame."""
    return from_q(conn(query), dataset)
