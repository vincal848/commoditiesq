from datetime import UTC, date, datetime

import polars as pl
import pytest

from commoditiesq.core.errors import SchemaError
from commoditiesq.core.schemas import SCHEMAS, validate


def _settlements() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "trade_date": [date(2026, 9, 30)],
            "root": ["CL"],
            "contract": ["CLZ26"],
            "delivery_start": [date(2026, 12, 1)],
            "delivery_end": [date(2026, 12, 31)],
            "settle": [71.42],
            "volume": [250_000],
            "open_interest": [310_000],
            "source": ["cme"],
            "unit": ["USD/bbl"],
            "currency": ["USD"],
            "available_utc": [datetime(2026, 9, 30, 19, 30, tzinfo=UTC)],
        },
        schema=SCHEMAS["futures_settlements"],
    )


def test_valid_frame_passes_in_canonical_column_order() -> None:
    df = _settlements()
    shuffled = df.select(reversed(df.columns))
    assert validate(shuffled, "futures_settlements").columns == df.columns


def test_missing_and_extra_columns_are_named() -> None:
    df = _settlements().drop("settle").with_columns(pl.lit(1.0).alias("price"))
    with pytest.raises(SchemaError, match=r"missing columns \['settle'\].*unexpected columns \['price'\]"):
        validate(df, "futures_settlements")


def test_wrong_dtype_is_rejected() -> None:
    # Naive timestamps would silently mix time zones across vendors.
    df = _settlements().with_columns(pl.col("available_utc").dt.replace_time_zone(None))
    with pytest.raises(SchemaError, match="available_utc is"):
        validate(df, "futures_settlements")


def test_rows_without_available_utc_are_rejected() -> None:
    df = _settlements().with_columns(pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("available_utc"))
    with pytest.raises(SchemaError, match="1 rows have no available_utc"):
        validate(df, "futures_settlements")


def test_unknown_dataset() -> None:
    with pytest.raises(SchemaError, match="unknown dataset"):
        validate(_settlements(), "nope")


def test_every_schema_carries_provenance() -> None:
    for name, schema in SCHEMAS.items():
        assert schema.names()[-4:] == ["source", "unit", "currency", "available_utc"], name
