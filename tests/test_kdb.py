"""kdb+/q interop through PyKX (optional extra: commoditiesq[kdb]).

Goals:
- every canonical dataset survives Polars -> q -> Polars unchanged, including
  UTC timestamps (q timestamps carry no zone), dates, integer widths and nulls;
- from_q validates against the dataset schema;
- to_kdb / from_kdb work through any PyKX-style connection (tested with a fake);
- the native q analytics in q/cq.q agree with the Python engines (needs a
  licensed q; skipped otherwise).

Runs in PyKX's unlicensed mode, which supports conversions and IPC.
"""

import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pytest

os.environ.setdefault("PYKX_UNLICENSED", "true")
os.environ.setdefault("PYKX_NO_ALLOCATOR", "true")  # see commoditiesq.interop.kdb
kx = pytest.importorskip("pykx")

from commoditiesq.core.errors import SchemaError  # noqa: E402
from commoditiesq.core.schemas import SCHEMAS  # noqa: E402
from commoditiesq.interop.kdb import from_kdb, from_q, to_kdb, to_q  # noqa: E402

Q_SCRIPT = Path(__file__).parent.parent / "q" / "cq.q"


def _sample(schema: pl.Schema) -> pl.DataFrame:
    """Two rows per dataset, with a null in every nullable-looking column of the second row."""
    values: dict[str, list[Any]] = {}
    for name, dtype in schema.items():
        if dtype == pl.Datetime("us", "UTC"):
            values[name] = [datetime(2026, 1, 2, 15, 30, tzinfo=UTC), datetime(2026, 7, 1, 4, 0, tzinfo=UTC)]
        elif dtype == pl.Date:
            values[name] = [date(2026, 1, 2), date(2026, 12, 31)]
        elif dtype == pl.Float64:
            values[name] = [
                3.25,
                None if name not in ("price", "settle", "value", "lmp", "load_mw") else -1.5,
            ]
        elif dtype == pl.Int64:
            values[name] = [250_000, None]
        elif dtype == pl.Int32:
            values[name] = [60, 0]
        else:
            values[name] = [
                "USD" if name == "currency" else f"{name}-a",
                None if name == "currency" else f"{name}-b",
            ]
    return pl.DataFrame(values, schema=schema)


@pytest.mark.parametrize("dataset", sorted(SCHEMAS))
def test_round_trip_every_dataset(dataset: str) -> None:
    frame = _sample(SCHEMAS[dataset])
    back = from_q(to_q(frame), dataset)
    assert back.schema == frame.schema
    assert back.equals(frame), (frame, back)


def test_from_q_validates_the_schema() -> None:
    frame = _sample(SCHEMAS["spot_prices"]).drop("price")
    with pytest.raises(SchemaError, match="missing columns"):
        from_q(to_q(frame), "spot_prices")


def test_from_q_without_dataset_restores_utc() -> None:
    frame = _sample(SCHEMAS["weather_obs"])
    back = from_q(to_q(frame))
    assert back["ts_utc"].dtype == pl.Datetime("us", "UTC")
    assert back["ts_utc"].to_list() == frame["ts_utc"].to_list()


class _FakeConnection:
    """Stands in for pykx.SyncQConnection: callable with a q expression and arguments."""

    def __init__(self) -> None:
        self.tables: dict[str, Any] = {}
        self.calls: list[str] = []

    def __call__(self, expr: str, *args: Any) -> Any:
        self.calls.append(expr)
        if expr == "{x set y}":
            self.tables[str(args[0])] = args[1]
            return args[0]
        return self.tables[expr.removeprefix("select from ").split()[0]]


def test_to_and_from_kdb_through_a_connection() -> None:
    conn = _FakeConnection()
    frame = _sample(SCHEMAS["power_lmp"])
    to_kdb(conn, frame, "lmp")
    assert conn.calls == ["{x set y}"]
    back = from_kdb(conn, "select from lmp", "power_lmp")
    assert back.equals(frame)


@pytest.mark.skipif(not kx.licensed, reason="needs a licensed q to run q/cq.q")
def test_q_analytics_match_python() -> None:
    from commoditiesq.pricing.engines import black76

    kx.q(f"\\l {Q_SCRIPT.as_posix()}")
    cases: tuple[tuple[Literal["call", "put"], int], ...] = (("call", 1), ("put", 0))
    for kind, flag in cases:
        q_price = float(kx.q(".cq.black76", 70.0, 72.0, 0.35, 0.5, 0.98, flag).py())
        assert q_price == pytest.approx(black76(70.0, 72.0, 0.35, 0.5, 0.98, kind), rel=1e-6)


@pytest.mark.skipif(not kx.licensed, reason="needs a licensed q to run q/cq.q")
def test_q_flat_curve_lookup_matches_forward_curve() -> None:
    import numpy as np

    from commoditiesq.curves import ForwardCurve

    starts = [date(2026, 3, 1), date(2026, 4, 1), date(2026, 6, 1)]
    ends = [date(2026, 3, 31), date(2026, 4, 30), date(2026, 6, 30)]
    curve = ForwardCurve(
        date(2026, 1, 2), ("H", "J", "M"), np.array(starts, dtype="datetime64[D]"),
        np.array(ends, dtype="datetime64[D]"), np.array([70.0, 71.0, 72.0]), "USD/bbl",
    )  # fmt: skip
    kx.q(rf"\l {Q_SCRIPT.as_posix()}")
    for d in (date(2026, 2, 1), date(2026, 3, 15), date(2026, 4, 30), date(2026, 5, 10), date(2026, 6, 1)):
        q_value = float(kx.q(".cq.flat", starts, ends, [70.0, 71.0, 72.0], d).py())
        expected = float(curve.at(d)[0])
        assert (np.isnan(q_value) and np.isnan(expected)) or q_value == expected, d
