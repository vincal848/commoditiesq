"""Bring your own data: conform, read_files, register_source, parse_ticker, register_spec.

Goals:
- a vendor export with its own column names and tickers comes out in the library's schema,
  with the library's contract codes and delivery dates, and stamped when it became known
  (never guessed: no stamp, no rows);
- one-digit years resolve against each row's own trade date;
- naive times are read in the given zone;
- a registered source serves cq.get and cq.market like a built-in vendor, filtered to the
  query window, cached only when allowed, and cannot shadow a built-in vendor;
- a registered contract spec works through the adapters.
"""

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import commoditiesq as cq
from commoditiesq.core.errors import SchemaError
from commoditiesq.data import conform, read_files, register_source, unregister_source
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.instruments import SPECS, ContractSpec, Ticker, parse_ticker, register_spec
from commoditiesq.instruments.calendars import CME
from commoditiesq.instruments.contract import Commodity

ET = "America/New_York"


def _bloomberg_export(start: date, days: int) -> pl.DataFrame:
    """What a desk's BDH pull looks like: tickers, string dates, PX_SETTLE, PX_VOLUME, OPEN_INT."""
    rng = np.random.default_rng(0)
    rows = []
    d, level = start, 80.0
    for _ in range(days):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        level *= float(np.exp(rng.normal(0, 0.02)))
        first = date(d.year + d.month // 12, d.month % 12 + 1, 1)  # front: next month (roughly)
        for k in range(4):
            m = (first.month - 1 + k) % 12 + 1
            y = first.year + (first.month - 1 + k) // 12
            code = f"CL{'FGHJKMNQUVXZ'[m - 1]}{y % 10} Comdty"
            rows.append((d.isoformat(), code, round(level - 0.3 * k, 2), 1000, 5000))
        d += timedelta(days=1)
    return pl.DataFrame(rows, schema=["DATE", "TICKER", "PX_SETTLE", "PX_VOLUME", "OPEN_INT"], orient="row")


MAP = {"DATE": "trade_date", "TICKER": "contract", "PX_SETTLE": "settle", "PX_VOLUME": "volume",
       "OPEN_INT": "open_interest"}  # fmt: skip


def test_conform_a_bloomberg_export() -> None:
    raw = _bloomberg_export(date(2014, 3, 3), 5)
    out = conform(raw, "futures_settlements", rename=MAP, source="bloomberg", unit="USD/bbl",
                  currency="USD", available_time=time(17, 30), tz=ET)  # fmt: skip
    first = out.row(0, named=True)
    assert first["contract"] == "CLJ14"  # "CLJ4 Comdty" in March 2014 is April 2014
    assert first["root"] == "CL"
    assert first["delivery_start"] == date(2014, 4, 1)
    assert first["delivery_end"] == date(2014, 4, 30)
    # 17:30 New York on 3 March 2014 (EST) is 22:30 UTC.
    assert first["available_utc"] == datetime(2014, 3, 3, 22, 30, tzinfo=UTC)
    assert out["volume"].dtype == pl.Int64
    # The same export from 2024 reads its one-digit years as the 2020s.
    later = conform(_bloomberg_export(date(2024, 3, 4), 1), "futures_settlements", rename=MAP,
                    unit="USD/bbl", currency="USD", available_time=time(17, 30), tz=ET)  # fmt: skip
    assert later["contract"][0] == "CLJ24"


def test_when_rows_became_known_is_never_guessed() -> None:
    frame = pl.DataFrame({"ts": ["2025-01-02 10:00"], "location": ["Henry Hub"], "price": [3.4]})
    kw = {"rename": {"ts": "ts_utc"}, "unit": "USD/MMBtu", "currency": "USD"}
    with pytest.raises(ValueError, match="say when each row became known"):
        conform(frame, "spot_prices", **kw)  # type: ignore[arg-type]
    lagged = conform(frame, "spot_prices", available=timedelta(hours=2), tz=ET, **kw)  # type: ignore[arg-type]
    # Naive 10:00 New York (EST) is 15:00 UTC; known two hours later.
    assert lagged["ts_utc"][0] == datetime(2025, 1, 2, 15, tzinfo=UTC)
    assert lagged["available_utc"][0] == datetime(2025, 1, 2, 17, tzinfo=UTC)
    stamped = frame.with_columns(pl.lit("2025-01-03 09:00").alias("pub"))
    by_col = conform(stamped, "spot_prices", available="pub", **kw)  # type: ignore[arg-type]
    assert by_col["available_utc"][0] == datetime(2025, 1, 3, 9, tzinfo=UTC)
    with pytest.raises(ValueError, match="say when"):
        conform(frame, "spot_prices", available=timedelta(0), available_time=time(9), **kw)  # type: ignore[arg-type]


def test_date_rows_with_a_lag_count_from_the_end_of_the_day() -> None:
    raw = _bloomberg_export(date(2024, 3, 4), 1)
    out = conform(raw, "futures_settlements", rename=MAP, unit="USD/bbl", currency="USD",
                  available=timedelta(hours=1))  # fmt: skip
    assert out["available_utc"][0] == datetime(2024, 3, 5, 1, tzinfo=UTC)


def test_missing_columns_raise_or_fill() -> None:
    raw = _bloomberg_export(date(2024, 3, 4), 1).drop("PX_VOLUME", "OPEN_INT")
    kw = {"rename": {"DATE": "trade_date", "TICKER": "contract", "PX_SETTLE": "settle"}, "unit": "USD/bbl",
          "currency": "USD", "available_time": time(17, 30), "tz": ET}  # fmt: skip
    with pytest.raises(SchemaError, match="missing columns"):
        conform(raw, "futures_settlements", **kw)  # type: ignore[arg-type]
    out = conform(raw, "futures_settlements", fill_null=("volume", "open_interest"), **kw)  # type: ignore[arg-type]
    assert out["volume"].null_count() == out.height
    with pytest.raises(ValueError, match="not a futures_settlements column"):
        conform(raw, "futures_settlements", fill_null=("vol",), **kw)  # type: ignore[arg-type]


def test_read_files_globs_and_mixed_formats(tmp_path: Path) -> None:
    a, b = _bloomberg_export(date(2024, 3, 4), 2), _bloomberg_export(date(2024, 3, 6), 2)
    a.write_csv(tmp_path / "cl_1.csv")
    b.write_parquet(tmp_path / "cl_2.parquet")
    out = read_files([tmp_path / "cl_*.csv", tmp_path / "cl_*.parquet"], "futures_settlements", rename=MAP,
                     unit="USD/bbl", currency="USD", available_time=time(17, 30), tz=ET)  # fmt: skip
    assert out.height == a.height + b.height
    with pytest.raises(FileNotFoundError):
        read_files(tmp_path / "nothing_*.csv", "futures_settlements")


@pytest.fixture
def bbg() -> object:
    calls: list[FuturesQuery] = []
    raw = _bloomberg_export(date(2024, 1, 2), 140)

    def load(q: FuturesQuery) -> pl.DataFrame:
        calls.append(q)
        return conform(raw, "futures_settlements", rename=MAP, source="bloomberg", unit="USD/bbl",
                       currency="USD", available_time=time(17, 30), tz=ET)  # fmt: skip

    register_source("futures_settlements", "bbg", load, cache=False)
    yield calls
    unregister_source("futures_settlements", "bbg")


def test_registered_source_serves_get_and_market(bbg: list[FuturesQuery], tmp_path: Path) -> None:
    got = cq.get("futures_settlements", "bbg", start="2024-03-01", end="2024-03-31", roots=["CL"],
                 data_home=tmp_path)  # fmt: skip
    days = got["trade_date"].to_list()
    assert min(days) >= date(2024, 3, 1)
    assert max(days) <= date(2024, 3, 31)
    assert bbg[-1].roots == ("CL",)
    cq.get(
        "futures_settlements", "bbg", start="2024-03-01", end="2024-03-31", roots=["CL"], data_home=tmp_path
    )
    assert len(bbg) == 2  # cache=False: asked again
    m = cq.market(["CL"], date(2024, 6, 28), vendor="bbg", rate=0.04, data_home=tmp_path)
    assert m.forward("CL") > 0
    assert 0.1 < m.vols["CL"] < 0.6  # 2% daily moves: about 32% a year
    with pytest.raises(ValueError, match="already serves"):
        register_source("futures_settlements", "bbg", lambda q: pl.DataFrame())


def test_built_in_vendors_cannot_be_shadowed() -> None:
    with pytest.raises(ValueError, match="built in"):
        register_source("futures_settlements", "eia", lambda q: pl.DataFrame(), replace=True)
    with pytest.raises(ValueError, match="built in"):
        unregister_source("futures_settlements", "eia")


@pytest.mark.parametrize(
    ("text", "asof", "expected"),
    [
        ("CLZ24", None, Ticker("CL", 2024, 12)),
        ("CLZ2024", None, Ticker("CL", 2024, 12)),
        ("CLZ4", date(2014, 6, 1), Ticker("CL", 2014, 12)),
        ("CLZ4", date(2026, 10, 18), Ticker("CL", 2034, 12)),
        ("CLZ5", date(2026, 10, 18), Ticker("CL", 2025, 12)),  # within a year back: history
        ("CLZ4", None, Ticker("CL", 2024, 12)),
        ("CLZ9", date(2020, 6, 1), Ticker("CL", 2019, 12)),  # across a decade, a year back
        ("C Z4 Comdty", date(2024, 1, 1), Ticker("ZC", 2024, 12)),
        ("CO1 Comdty", None, Ticker("BZ", position=1)),
        ("LCOZ4", date(2024, 1, 1), Ticker("BZ", 2024, 12)),
        ("CLc1", None, Ticker("CL", position=1)),
        ("NGF25", None, Ticker("NG", 2025, 1)),
        ("HGH25", None, Ticker("HG", 2025, 3)),
        ("TFMM5", date(2025, 1, 1), Ticker("TFM", 2025, 6)),
    ],
)
def test_parse_ticker(text: str, asof: date | None, expected: Ticker) -> None:
    assert parse_ticker(text, asof=asof) == expected


def test_parse_ticker_overrides_and_errors() -> None:
    assert parse_ticker("WTIZ24", roots={"WTI": "CL"}).code == "CLZ24"
    with pytest.raises(ValueError, match="generic"):
        _ = parse_ticker("CL1 Comdty").code
    with pytest.raises(ValueError, match="cannot read"):
        parse_ticker("crude oil")


def test_registered_spec_works_through_the_adapters() -> None:
    def expiry(year: int, month: int, cal: object) -> date:
        return date(year, month, 1) - timedelta(days=5)

    gas = Commodity("example gas", "natgas", "MMBtu")
    spec = ContractSpec(
        "XGAS", "Example gas", "Example", gas, CME, expiry, 10_000, "USD/MMBtu", 0.001, "financial"
    )
    register_spec(spec)
    try:
        with pytest.raises(ValueError, match="already registered"):
            register_spec(spec)
        frame = pl.DataFrame({"trade_date": ["2025-01-02"], "contract": ["XGASH25"], "settle": [3.1]})
        out = conform(frame, "futures_settlements", unit="USD/MMBtu", currency="USD", fill_null=("volume",
                      "open_interest"), available_time=time(17), tz=ET)  # fmt: skip
        assert out["delivery_start"][0] == date(2025, 3, 1)
        assert out["root"][0] == "XGAS"
    finally:
        SPECS.pop("XGAS", None)
    with pytest.raises(ValueError, match="no contract spec"):
        conform(frame, "futures_settlements", unit="USD/MMBtu", currency="USD",
                fill_null=("volume", "open_interest"), available_time=time(17), tz=ET)  # fmt: skip
