"""Datastream futures from WRDS exports (local files; the rows are licensed and never in the repo).

Goals:
- transform maps ROOT+MMYY mnemonics to this package's contracts, drops the contract-days WRDS
  repeats and settles after expiry, keeps the nearest N contracts per date, and validates;
- extract reads the export folder by Datastream root, and fails loudly when it is missing;
- the fetcher never caches (licensed data stays in the user's folder);
- with the real exports on this machine, CL settles match EIA's contract 1 and 2 settles.
"""

import gzip
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import commoditiesq as cq
from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.datastream import delivery

FIXTURES = Path(__file__).parent / "fixtures"
REAL = Path(os.environ.get("CQ_DATASTREAM_REAL", "")) if os.environ.get("CQ_DATASTREAM_REAL") else None

JAN: dict[str, Any] = {"start": "2026-01-01", "end": "2026-01-31"}
# Made-up numbers in the WRDS export layout (not Datastream data).
EXPORT = b"""FutCode,Date_,Volume,Settlement,OpenInterest,DSMnem,ContrDate,LastTrdDate,FirstNoticeDate
1,2026-01-15,1000,60.10,5000,NCL0226,0226,2026-01-20,2026-01-22
1,2026-01-15,1000,60.10,5000,NCL0226,0226,2026-01-20,2026-01-22
2,2026-01-15,800,60.60,4000,NCL0326,0326,2026-02-20,2026-02-24
3,2026-01-15,200,61.00,3000,NCL0426,0426,2026-03-20,2026-03-24
1,2026-01-20,900,61.20,100,NCL0226,0226,2026-01-20,2026-01-22
2,2026-01-20,950,61.50,4100,NCL0326,0326,2026-02-20,2026-02-24
3,2026-01-20,300,61.90,3100,NCL0426,0426,2026-03-20,2026-03-24
1,2026-01-21,10,61.25,0,NCL0226,0226,2026-01-20,2026-01-22
2,2026-01-21,990,61.70,4200,NCL0326,0326,2026-02-20,2026-02-24
3,2026-01-21,310,62.00,3200,NCL0426,0426,2026-03-20,2026-03-24
4,2026-01-21,,NA,,NCL0526,0526,2026-04-21,2026-04-23
"""


def _transform(contracts: int = 2) -> pl.DataFrame:
    q = FuturesQuery(date(2026, 1, 1), date(2026, 1, 31), ("CL",), contracts)
    raw = {"CL/ncl.csv.gz": gzip.compress(EXPORT)}
    return validate(fetcher("futures_settlements", "datastream").transform(raw, q), "futures_settlements")


def test_mnemonics_map_to_delivery_months() -> None:
    assert delivery("NCL0609") == (2009, 6)
    assert delivery("NCL1283") == (1983, 12)
    with pytest.raises(ValueError, match="MMYY"):
        delivery("NCL1326")


def test_transform_keeps_the_nearest_contracts_once() -> None:
    df = _transform(contracts=2)
    rows = df.select("trade_date", "contract", "settle").rows()
    assert rows == [
        (date(2026, 1, 15), "CLG26", 60.10),  # the repeated row appears once
        (date(2026, 1, 15), "CLH26", 60.60),
        (date(2026, 1, 20), "CLG26", 61.20),  # expiry day: still the front
        (date(2026, 1, 20), "CLH26", 61.50),
        (date(2026, 1, 21), "CLH26", 61.70),  # after expiry CLG26 drops out
        (date(2026, 1, 21), "CLJ26", 62.00),
    ]
    first = df.row(0, named=True)
    assert (first["delivery_start"], first["volume"], first["open_interest"]) == (
        date(2026, 2, 1),
        1000,
        5000,
    )
    assert first["available_utc"] == datetime(2026, 1, 15, 22, tzinfo=UTC)  # 17:00 EST
    assert set(df["source"]) == {"datastream"}
    assert (
        _transform(contracts=3).filter(pl.col("trade_date") == date(2026, 1, 21)).height == 2
    )  # NA settle dropped


def test_extract_reads_the_export_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CQ_DATASTREAM_DIR", str(tmp_path))
    (tmp_path / "ncl_2026.csv.gz").write_bytes(gzip.compress(EXPORT))
    (tmp_path / "nng_2026.csv").write_bytes(b"Date_,Settlement,DSMnem\n")
    later = datetime(2030, 1, 1, tzinfo=UTC)
    cache = tmp_path / "cache"
    df = cq.get(
        "futures_settlements", "datastream", data_home=cache, now=later, **JAN, roots=["CL"], contracts=2
    )
    assert df.height == 6
    assert not (tmp_path / "cache").exists()  # never cached
    with pytest.raises(FileNotFoundError, match="NHO"):
        cq.get("futures_settlements", "datastream", **JAN, roots=["HO"])
    with pytest.raises(ValueError, match="no Datastream root"):
        cq.get("futures_settlements", "datastream", **JAN, roots=["TFM"])
    monkeypatch.setenv("CQ_DATASTREAM_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="CQ_DATASTREAM_DIR"):
        cq.get("futures_settlements", "datastream", **JAN, roots=["CL"])


@pytest.mark.skipif(REAL is None, reason="set CQ_DATASTREAM_REAL to a folder of real WRDS exports")
def test_real_exports_match_eia_settles(monkeypatch: pytest.MonkeyPatch) -> None:
    from commoditiesq.data.fetchers.eia import FUTURES_SERIES

    assert REAL is not None
    monkeypatch.setenv("CQ_DATASTREAM_DIR", str(REAL))
    ds = cq.get(
        "futures_settlements", "datastream", start="2015-01-01", end="2023-12-31", roots=["CL"], contracts=2
    )
    raw = {f"CL{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES['CL'][n - 1]}.xls.gz").read_bytes())
           for n in (1, 2)}  # fmt: skip
    eia = fetcher("futures_settlements", "eia").transform(
        raw, FuturesQuery(date(2015, 1, 1), date(2023, 12, 31), ("CL",), 2)
    )
    both = ds.join(eia, on=["trade_date", "contract"], suffix="_eia")
    assert both.height > 0.95 * eia.height
    gap = (both["settle"] - both["settle_eia"]).abs()
    assert max(gap.to_list()) < 1e-3  # 2015-2023: every matched contract-day settles identically
