"""California (and from November 2014 joint California-Quebec) cap-and-trade auction results.

CARB publishes the full history only as a PDF summary table, read here with
pypdf (pip install "commoditiesq[carbon]"). The summary gives each auction's
month, not its day, so `date` is the first of the month and results are
stamped available from the first of the next month (CARB posts them about a
week after the auction).
"""

import io
import re
from datetime import UTC, date, datetime, timedelta

import polars as pl

from ...instruments.calendars import shift_month
from .. import http
from ..datasets import AuctionQuery
from ..fetcher import Fetcher, Raw, register

URL = "https://ww2.arb.ca.gov/sites/default/files/2020-08/results_summary.pdf"
# Spelled out, not strftime: month names follow the locale.
_MONTHS = ["January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"]  # fmt: skip
# Month Year [Joint] Auction #N, then offered, sold, price for current and then advance (future vintage)
# allowances. Stray single characters can sit between the name and the numbers in the extracted text.
_ROW = re.compile(
    rf"({'|'.join(_MONTHS)}) (\d{{4}}) (Joint )?Auction #(\d+)(?: \d\b)*"
    r" ([\d,]+) ([\d,]+) \$([\d.]+) ([\d,]+) ([\d,]+) \$([\d.]+)"
)


def _text(pdf: bytes) -> str:
    try:
        import pypdf
    except ImportError as e:  # optional dependency
        raise ImportError('CARB auction results need pypdf: pip install "commoditiesq[carbon]"') from e
    pages = pypdf.PdfReader(io.BytesIO(pdf)).pages
    return " ".join(" ".join(page.extract_text().split()) for page in pages)


def _int(s: str) -> int:
    return int(s.replace(",", ""))


@register
class CarbAuctions(Fetcher[AuctionQuery]):
    dataset = "allowance_auctions"
    vendor = "carb"
    query_type = AuctionQuery
    # Results are stamped from the first of the month after the auction: up to a month past query.end.
    publish_lag = timedelta(days=35)

    def extract(self, query: AuctionQuery) -> Raw:
        body = http.get(URL)
        return {} if body is None else {"summary": body}

    def transform(self, raw: Raw, query: AuctionQuery) -> pl.DataFrame:
        if "summary" not in raw:
            return self.empty()
        records = []
        for m in _ROW.finditer(_text(raw["summary"])):
            month, year, joint, number = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
            day = date(year, _MONTHS.index(month) + 1, 1)
            if not query.start <= day <= query.end:
                continue
            available = datetime(*shift_month(day.year, day.month, 1), 1, tzinfo=UTC)
            for offering, (offered, sold, price) in (
                ("current", m.group(5, 6, 7)),
                ("future_vintage", m.group(8, 9, 10)),
            ):
                records.append(
                    {
                        "auction": number,
                        "date": day,
                        "program": "CA-QC" if joint else "CA",
                        "offering": offering,
                        "quantity_offered": _int(offered),
                        "ccr_sold": None,
                        "quantity_sold": _int(sold),
                        "clearing_price": float(price),
                        "total_proceeds": None,
                        "source": "carb",
                        "unit": "USD/metric ton CO2e",
                        "currency": "USD",
                        "available_utc": available,
                    }
                )
        if not records:
            return self.empty()
        return pl.DataFrame(records, schema=self.empty().schema).sort("date", "offering")
