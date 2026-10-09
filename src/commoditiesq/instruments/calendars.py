"""Exchange business-day calendars and the date arithmetic expiry rules need."""

import calendar as _calendar
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache

import holidays


@dataclass(frozen=True)
class TradingCalendar:
    """Business days for one exchange: weekdays minus the exchange's holidays.

    `market` is a code understood by `holidays.financial_holidays`.
    """

    name: str
    market: str

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in _holidays(self.market, d.year)

    def add_business_days(self, d: date, n: int) -> date:
        """The date n business days after d (before it if n < 0). d need not be a business day."""
        step = 1 if n >= 0 else -1
        while n:
            d += timedelta(days=step)
            if self.is_business_day(d):
                n -= step
        return d

    def last_business_day(self, year: int, month: int) -> date:
        d = month_end(year, month)
        while not self.is_business_day(d):
            d -= timedelta(days=1)
        return d


@cache
def _holidays(market: str, year: int) -> holidays.HolidayBase:
    if market == "UK":  # England and Wales bank holidays, the "UK business day" of ICE gas contracts
        return holidays.country_holidays("GB", subdiv="ENG", years=year)
    h = holidays.financial_holidays(market, years=year)
    boxing_day = date(year, 12, 26)
    if market == "IFEU" and boxing_day.weekday() < 5:
        # python-holidays' IFEU calendar lacks Boxing Day, when ICE Futures Europe is closed (its coal
        # expiry calendar moves Dec 2031 off Friday the 26th).
        # ponytail: weekend substitute days are not modeled; add them if one ever lands on an expiry.
        h[boxing_day] = "Boxing Day"
    return h


def month_end(year: int, month: int) -> date:
    return date(year, month, _calendar.monthrange(year, month)[1])


def shift_month(year: int, month: int, n: int) -> tuple[int, int]:
    """(year, month) moved by n months."""
    k = year * 12 + (month - 1) + n
    return k // 12, k % 12 + 1


# CME energy settles on the NYSE holiday schedule (Good Friday closed; Columbus
# and Veterans Day open, unlike the US federal calendar).
# ponytail: one-off CME closures that differ from NYSE are not modeled; override
# with a custom TradingCalendar if one ever lands on an expiry.
CME = TradingCalendar("CME", "NYSE")
ICE_EUROPE = TradingCalendar("ICE Futures Europe", "IFEU")
UK = TradingCalendar("UK business days", "UK")
