"""RGGI CO2 allowance auctions (keyless HTML table on rggi.org).

Goals: every auction in a canonical allowance_auctions schema; numbers parsed
from their display format ($, thousands separators, '--' as null); results
stamped when RGGI publishes them (two days after the auction), not before.
"""

import gzip
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import AuctionQuery
from commoditiesq.data.fetcher import fetcher

FIXTURES = Path(__file__).parent / "fixtures"


def _auctions(start: date = date(2008, 1, 1), end: date = date(2026, 12, 31)) -> pl.DataFrame:
    raw = {"page": gzip.decompress((FIXTURES / "rggi_prices_volumes.html.gz").read_bytes())}
    return validate(
        fetcher("allowance_auctions", "rggi").transform(raw, AuctionQuery(start, end)), "allowance_auctions"
    )


def test_latest_and_first_auction() -> None:
    df = _auctions()
    latest = df.filter((pl.col("auction") == 73) & (pl.col("offering") == "current")).row(0, named=True)
    assert latest["date"] == date(2026, 9, 9)
    assert latest["clearing_price"] == 37.65
    assert latest["quantity_offered"] == 27_389_847
    assert latest["ccr_sold"] == 1_148_000
    assert latest["quantity_sold"] == 28_537_847
    assert latest["total_proceeds"] == 1_074_449_939.55
    first = df.filter((pl.col("auction") == 1) & (pl.col("offering") == "current")).row(0, named=True)
    assert first["clearing_price"] == 3.07
    assert first["ccr_sold"] is None  # shown as '--'
    assert set(df["program"]) == {"RGGI"}
    assert set(df["unit"]) == {"USD/short ton CO2"}


def test_one_row_per_auction_and_offering() -> None:
    """Auctions 3-14 also sold future-vintage allowances, listed as '(Future)' rows."""
    df = _auctions()
    assert df.select("auction", "offering").is_unique().all()
    current = df.filter(pl.col("offering") == "current")
    future = df.filter(pl.col("offering") == "future_vintage")
    assert current.height == 73
    assert sorted(future["auction"]) == list(range(3, 15))
    unsold = future.filter(pl.col("auction") == 14).row(0, named=True)
    assert unsold["quantity_sold"] == 0
    assert unsold["clearing_price"] is None


def test_published_two_days_later() -> None:
    row = _auctions().filter(pl.col("auction") == 73).row(0, named=True)
    # Auction Wednesday 9 Sep 2026; results Friday 11 Sep; stamped 17:00 ET (21:00 UTC).
    assert row["available_utc"] == datetime(2026, 9, 11, 21, tzinfo=UTC)


def test_date_filter() -> None:
    df = _auctions(date(2024, 1, 1), date(2024, 12, 31))
    assert df["date"].dt.year().unique().to_list() == [2024]
    assert df.filter(pl.col("offering") == "current").height == 4  # quarterly
