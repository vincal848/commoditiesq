"""Fetcher base class and the (dataset, vendor) registry.

A fetcher has two steps, kept apart so vendor parsing is testable offline:
    extract(query)        network only: returns raw payloads keyed by a label
    transform(raw, query) pure: payloads -> frame in the dataset's canonical schema
"""

from abc import ABC, abstractmethod
from datetime import UTC, datetime, time, timedelta
from typing import Any, ClassVar

import polars as pl

from ..core.schemas import SCHEMAS
from .datasets import Query

Raw = dict[str, bytes]


class Fetcher[Q: Query](ABC):
    dataset: ClassVar[str]
    vendor: ClassVar[str]
    query_type: ClassVar[type[Query]]
    # How long after a day ends its data is complete at the vendor.
    publish_lag: ClassVar[timedelta] = timedelta(days=1)

    @abstractmethod
    def extract(self, query: Q) -> Raw: ...

    @abstractmethod
    def transform(self, raw: Raw, query: Q) -> pl.DataFrame: ...

    def empty(self) -> pl.DataFrame:
        """A zero-row frame in this dataset's schema, for queries the vendor has no data for."""
        return pl.DataFrame(schema=SCHEMAS[self.dataset])

    def is_final(self, query: Q, now: datetime) -> bool:
        """True once the vendor can no longer add or revise data for this query (safe to cache)."""
        return datetime.combine(query.end + timedelta(days=1), time(), UTC) + self.publish_lag <= now


_REGISTRY: dict[tuple[str, str], type[Fetcher[Any]]] = {}


def register[F: type[Fetcher[Any]]](cls: F) -> F:
    key = (cls.dataset, cls.vendor)
    if key in _REGISTRY:
        raise ValueError(f"fetcher already registered for {key}")
    _REGISTRY[key] = cls
    return cls


def vendors(dataset: str) -> list[str]:
    """Vendors that serve `dataset`."""
    return sorted(v for d, v in _REGISTRY if d == dataset)


def fetcher(dataset: str, vendor: str | None = None) -> Fetcher[Any]:
    if vendor is None:
        available = vendors(dataset)
        if len(available) != 1:
            raise ValueError(
                f"{dataset}: pass vendor=, one of {available}" if available else f"no fetcher for {dataset!r}"
            )
        vendor = available[0]
    try:
        return _REGISTRY[(dataset, vendor)]()
    except KeyError:
        raise ValueError(f"no {vendor!r} fetcher for {dataset!r}; vendors: {vendors(dataset)}") from None
