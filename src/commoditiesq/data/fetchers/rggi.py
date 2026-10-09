"""RGGI (Regional Greenhouse Gas Initiative) CO2 allowance auction results, keyless.

rggi.org publishes every quarterly auction as one HTML table; results come out
two days after each auction.
"""

from datetime import date, datetime, time, timedelta
from html.parser import HTMLParser
from zoneinfo import ZoneInfo

import polars as pl

from .. import http
from ..datasets import AuctionQuery
from ..fetcher import Fetcher, Raw, register

URL = "https://www.rggi.org/auctions/auction-results/prices-volumes"
_ET = ZoneInfo("America/New_York")
RESULTS_LAG = timedelta(days=2)


class _Table(HTMLParser):
    """The text of every table row on the page."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = ""

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._row is not None and self._cell is not None:
            self._row.append(" ".join(self._cell.split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell += data


def _number(text: str) -> float | None:
    cleaned = text.replace("$", "").replace(",", "").strip()
    return None if cleaned in ("", "--") else float(cleaned)


@register
class RggiAuctions(Fetcher[AuctionQuery]):
    dataset = "allowance_auctions"
    vendor = "rggi"
    query_type = AuctionQuery
    publish_lag = timedelta(days=3)

    def extract(self, query: AuctionQuery) -> Raw:
        body = http.get(URL)
        return {"page": body} if body is not None else {}

    def transform(self, raw: Raw, query: AuctionQuery) -> pl.DataFrame:
        if "page" not in raw:
            return self.empty()
        table = _Table()
        table.feed(raw["page"].decode("utf-8", errors="replace"))
        header = table.rows[0]
        if header[:2] != ["Auction", "Date"]:
            raise ValueError(f"unexpected RGGI table header: {header}")
        records = []
        for cells in table.rows[1:]:
            record = dict(zip(header, cells, strict=False))
            day = date.fromisoformat(record["Date"])
            if not query.start <= day <= query.end:
                continue
            offered, ccr, sold = (
                _number(record[k]) for k in ("Quantity Offered", "CCR Sold", "Quantity Sold")
            )
            records.append(
                {
                    "auction": int(record["Auction"].split()[1]),
                    "date": day,
                    "program": "RGGI",
                    # Auctions 3-14 also offered future-vintage allowances, marked "(Future)".
                    "offering": "future_vintage" if "(Future)" in record["Auction"] else "current",
                    "quantity_offered": None if offered is None else int(offered),
                    "ccr_sold": None if ccr is None else int(ccr),
                    "quantity_sold": None if sold is None else int(sold),
                    "clearing_price": _number(record["Clearing Price"]),
                    "total_proceeds": _number(record["Total Proceeds"]),
                    "source": "rggi",
                    "unit": "USD/short ton CO2",
                    "currency": "USD",
                    "available_utc": datetime.combine(day + RESULTS_LAG, time(17), _ET).astimezone(
                        ZoneInfo("UTC")
                    ),
                }
            )
        if not records:
            return self.empty()
        return pl.DataFrame(records, schema=self.empty().schema).sort("auction", "offering")
