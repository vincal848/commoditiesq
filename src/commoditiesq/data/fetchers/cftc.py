"""CFTC Commitments of Traders, disaggregated futures-only report, keyless (Socrata API)."""

import json
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import holidays
import polars as pl

from .. import http
from ..datasets import CotQuery
from ..fetcher import Fetcher, Raw, register

URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"

# Common energy contract market codes.
MARKETS = {
    "WTI": "067651",
    "Henry Hub": "023651",
    "Brent last day": "06765T",
    "RBOB": "111659",
    "NY Harbor ULSD": "022651",
}

# category -> (long, short, spread) field names; the API's naming is irregular on purpose here.
CATEGORIES = {
    "producer": ("prod_merc_positions_long", "prod_merc_positions_short", None),
    "swap": ("swap_positions_long_all", "swap__positions_short_all", "swap__positions_spread_all"),
    "managed_money": (
        "m_money_positions_long_all",
        "m_money_positions_short_all",
        "m_money_positions_spread",
    ),
    "other": ("other_rept_positions_long", "other_rept_positions_short", "other_rept_positions_spread"),
    "nonreportable": ("nonrept_positions_long_all", "nonrept_positions_short_all", None),
}

_ET = ZoneInfo("America/New_York")


# Reports delayed by lapses in federal appropriations: as-of date -> publication date.
SHUTDOWN_RELEASES: dict[date, date] = {
    # Oct 2013 (CFTC release 6745-13): the first delayed report on 25 Oct, two more in the
    # week of 28 Oct, at least two in the week of 4 Nov, back on schedule by 8 Nov. Exact days
    # were not announced, so each report takes the last day of its week (never early).
    date(2013, 10, 1): date(2013, 10, 25),
    date(2013, 10, 8): date(2013, 11, 1),
    date(2013, 10, 15): date(2013, 11, 1),
    date(2013, 10, 22): date(2013, 11, 8),
    date(2013, 10, 29): date(2013, 11, 8),
    # Dec 2018 - Jan 2019 (CFTC release 7864-19): the 24 Dec report on Fri 1 Feb 2019, then one
    # each Tuesday and Friday until current. The dates follow that rule; the first current
    # report (as of 5 Mar) appeared on Fri 8 Mar 2019, as the rule implies.
    date(2018, 12, 24): date(2019, 2, 1),
    date(2018, 12, 31): date(2019, 2, 5),
    date(2019, 1, 8): date(2019, 2, 8),
    date(2019, 1, 15): date(2019, 2, 12),
    date(2019, 1, 22): date(2019, 2, 15),
    date(2019, 1, 29): date(2019, 2, 19),
    date(2019, 2, 5): date(2019, 2, 22),
    date(2019, 2, 12): date(2019, 2, 26),
    date(2019, 2, 19): date(2019, 3, 1),
    date(2019, 2, 26): date(2019, 3, 5),
    # Oct - Nov 2025 (CFTC release 9147-25, the 9 Dec 2025 schedule, which superseded 9138-25).
    date(2025, 9, 30): date(2025, 11, 19),
    date(2025, 10, 7): date(2025, 11, 21),
    date(2025, 10, 14): date(2025, 11, 25),
    date(2025, 10, 21): date(2025, 12, 2),
    date(2025, 10, 28): date(2025, 12, 5),
    date(2025, 11, 4): date(2025, 12, 9),
    date(2025, 11, 10): date(2025, 12, 10),
    date(2025, 11, 18): date(2025, 12, 12),
    date(2025, 11, 25): date(2025, 12, 15),
    date(2025, 12, 2): date(2025, 12, 17),
    date(2025, 12, 9): date(2025, 12, 19),
    date(2025, 12, 16): date(2025, 12, 23),
}


def release_utc(report_date: date) -> datetime:
    """When the report for as-of date `report_date` (normally a Tuesday) is public:
    the Friday of that week, 15:30 ET.

    In a week with a US federal holiday the CFTC releases late; this moves the
    stamp to the following Monday 15:30 ET, which is never earlier than the
    actual release (conservative, so backtests cannot see it early). As-of dates
    moved off Tuesday by a holiday still map to that week's Friday. Reports held
    back by government shutdowns take their actual publication date
    (SHUTDOWN_RELEASES), also at 15:30 ET.
    """
    if report_date in SHUTDOWN_RELEASES:
        return datetime.combine(SHUTDOWN_RELEASES[report_date], time(15, 30), _ET).astimezone(ZoneInfo("UTC"))
    friday = report_date + timedelta(days=(4 - report_date.weekday()) % 7)
    week = [friday - timedelta(days=i) for i in range(4, -1, -1)]  # Monday .. Friday
    us = holidays.country_holidays("US", years={d.year for d in week})
    day = friday + timedelta(days=3) if any(d in us for d in week) else friday
    return datetime.combine(day, time(15, 30), _ET).astimezone(ZoneInfo("UTC"))


@register
class CftcCot(Fetcher[CotQuery]):
    dataset = "cot_positions"
    vendor = "cftc"
    query_type = CotQuery
    publish_lag = timedelta(days=7)

    def extract(self, query: CotQuery) -> Raw:
        raw = {}
        for code in query.markets:
            where = (
                f"cftc_contract_market_code='{code}' AND report_date_as_yyyy_mm_dd between "
                f"'{query.start.isoformat()}T00:00:00' and '{query.end.isoformat()}T00:00:00'"
            )
            body = http.get(URL, {"$where": where, "$order": "report_date_as_yyyy_mm_dd", "$limit": "50000"})
            if body is not None:
                raw[code] = body
        return raw

    def transform(self, raw: Raw, query: CotQuery) -> pl.DataFrame:
        rows = []
        for body in raw.values():
            for r in json.loads(body):
                report_date = date.fromisoformat(r["report_date_as_yyyy_mm_dd"][:10])
                for category, (long, short, spread) in CATEGORIES.items():
                    rows.append(
                        {
                            "report_date": report_date,
                            "market_code": r["cftc_contract_market_code"].strip(),
                            "market": r["market_and_exchange_names"].strip(),
                            "category": category,
                            "long": int(r[long]),
                            "short": int(r[short]),
                            "spread": int(r[spread]) if spread else None,
                            "open_interest": int(r["open_interest_all"]),
                            "source": "cftc",
                            "unit": "contracts",
                            "currency": None,
                            "available_utc": release_utc(report_date),
                        }
                    )
        if not rows:
            return self.empty()
        frame = pl.DataFrame(rows, schema=self.empty().schema)
        return frame.filter(pl.col("report_date").is_between(query.start, query.end))
