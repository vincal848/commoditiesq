"""Contract specifications for the benchmark energy futures.

Expiry rules are written from the exchanges' contract specifications and
tested against published expiry calendars in tests/test_instruments.py.
"""

from datetime import date, timedelta

from .calendars import CME, ICE_EUROPE, TradingCalendar, shift_month
from .contract import Commodity, ContractSpec

WTI = Commodity("WTI crude oil", "crude", "bbl")
BRENT = Commodity("Brent crude oil", "crude", "bbl")
HENRY_HUB = Commodity("Henry Hub natural gas", "natgas", "MMBtu")
ULSD = Commodity("NY Harbor ULSD", "refined", "gal")
RBOB = Commodity("RBOB gasoline", "refined", "gal")
RGGI_ALLOWANCE = Commodity("RGGI CO2 allowance", "emissions", "short ton CO2")
API2_COAL = Commodity("API2 coal (CIF ARA, 6,000 kcal/kg NAR)", "coal", "tonne")
NEWCASTLE_COAL = Commodity("Newcastle coal (FOB, 6,000 kcal/kg NAR)", "coal", "tonne")


def wti_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    """3 business days before the 25th of the month before delivery; 4 if the 25th is not a business day."""
    y, m = shift_month(year, month, -1)
    twenty_fifth = date(y, m, 25)
    return cal.add_business_days(twenty_fifth, -3 if cal.is_business_day(twenty_fifth) else -4)


def henry_hub_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    """3rd-last business day of the month before delivery."""
    return cal.add_business_days(cal.last_business_day(*shift_month(year, month, -1)), -2)


def products_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    """Last business day of the month before delivery (NYMEX HO and RB)."""
    return cal.last_business_day(*shift_month(year, month, -1))


def brent_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    """Last business day of the second month before delivery (contracts from Mar 2016 on).

    If that is the business day before Christmas or New Year's Day, the
    business day before it instead.
    """
    d = cal.last_business_day(*shift_month(year, month, -2))
    before_holiday = {
        cal.add_business_days(date(d.year, 12, 25), -1),
        cal.add_business_days(date(d.year + 1, 1, 1), -1),
    }
    return cal.add_business_days(d, -1) if d in before_holiday else d


def coal_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    """Last Friday of the delivery month; the preceding business day if that Friday is a holiday (ICE)."""
    d = date(year, month, 1).replace(day=28) + timedelta(days=4)
    d -= timedelta(days=d.day)  # month end
    d -= timedelta(days=(d.weekday() - 4) % 7)  # back to Friday
    while not cal.is_business_day(d):
        d -= timedelta(days=1)
    return d


CL = ContractSpec(
    "CL", "Light Sweet Crude Oil (WTI)", "NYMEX", WTI, CME, wti_expiry, 1_000, "USD/bbl", 0.01, "physical"
)
BZ = ContractSpec(
    "BZ",
    "Brent Crude",
    "ICE Futures Europe",
    BRENT,
    ICE_EUROPE,
    brent_expiry,
    1_000,
    "USD/bbl",
    0.01,
    "financial",
)
NG = ContractSpec(
    "NG",
    "Henry Hub Natural Gas",
    "NYMEX",
    HENRY_HUB,
    CME,
    henry_hub_expiry,
    10_000,
    "USD/MMBtu",
    0.001,
    "physical",
)
HO = ContractSpec(
    "HO", "NY Harbor ULSD", "NYMEX", ULSD, CME, products_expiry, 42_000, "USD/gal", 0.0001, "physical"
)
RB = ContractSpec(
    "RB", "RBOB Gasoline", "NYMEX", RBOB, CME, products_expiry, 42_000, "USD/gal", 0.0001, "physical"
)

# Cash-settled on the monthly average of the Argus/McCloskey API2 and globalCOAL NEWC indices.
ATW = ContractSpec(
    "ATW", "API2 Rotterdam Coal", "ICE Futures Europe", API2_COAL, ICE_EUROPE, coal_expiry,
    1_000, "USD/tonne", 0.05, "financial",
)  # fmt: skip
NCF = ContractSpec(
    "NCF", "Newcastle Coal (globalCOAL)", "ICE Futures Europe", NEWCASTLE_COAL, ICE_EUROPE, coal_expiry,
    1_000, "USD/tonne", 0.05, "financial",
)  # fmt: skip

SPECS: dict[str, ContractSpec] = {s.root: s for s in (CL, BZ, NG, HO, RB, ATW, NCF)}
