"""cq.get: one call for any dataset from any vendor."""

import os
from datetime import UTC, datetime
from typing import Any

import polars as pl

from ..core.schemas import validate
from . import cache as _cache
from .fetcher import fetcher


def get(
    dataset: str,
    vendor: str | None = None,
    *,
    cache: bool = True,
    data_home: str | os.PathLike[str] | None = None,
    now: datetime | None = None,
    **query: Any,
) -> pl.DataFrame:
    """Fetch `dataset` in its canonical schema.

    Remaining keyword arguments build the dataset's query (start, end, and
    dataset-specific fields such as stations or locations). Final results
    are cached under get_data_home(); pass cache=False to always
    fetch.

        cq.get("spot_prices", "fred", start="2025-01-01", end="2025-03-31",
               locations=["Henry Hub", "WTI Cushing"])
    """
    f = fetcher(dataset, vendor)
    q = f.query_type(**query)
    path = _cache.cache_path(_cache.get_data_home(data_home), f.vendor, dataset, q) if cache else None
    if path is not None and path.exists():
        return pl.read_parquet(path)

    frame = validate(f.transform(f.extract(q), q), dataset)
    if path is not None and f.is_final(q, now or datetime.now(UTC)):
        _cache.write(frame, path)
    return frame
