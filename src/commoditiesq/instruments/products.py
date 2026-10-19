"""Contract specifications for the benchmark energy futures.

Expiry rules are written from the exchanges' contract specifications and
tested against published expiry calendars in tests/test_instruments.py.
"""

from datetime import date, timedelta

from .calendars import CME, ICE_EUROPE, UK, TradingCalendar, month_end, shift_month
from .contract import Commodity, ContractSpec

WTI = Commodity("WTI crude oil", "crude", "bbl")
BRENT = Commodity("Brent crude oil", "crude", "bbl")
HENRY_HUB = Commodity("Henry Hub natural gas", "natgas", "MMBtu")
ULSD = Commodity("NY Harbor ULSD", "refined", "gal")
RBOB = Commodity("RBOB gasoline", "refined", "gal")
RGGI_ALLOWANCE = Commodity("RGGI CO2 allowance", "emissions", "short ton CO2")
API2_COAL = Commodity("API2 coal (CIF ARA, 6,000 kcal/kg NAR)", "coal", "tonne")
NEWCASTLE_COAL = Commodity("Newcastle coal (FOB, 6,000 kcal/kg NAR)", "coal", "tonne")
TTF_GAS = Commodity("Dutch TTF natural gas", "natgas", "MWh", "EUR")
NBP_GAS = Commodity("UK NBP natural gas", "natgas", "therm", "GBP")
EU_ALLOWANCE = Commodity("EU ETS allowance", "emissions", "tonne CO2", "EUR")
GERMAN_POWER = Commodity("German power (DE-LU)", "power", "MWh", "EUR")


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
    """ICE Brent last trading day.

    From the March 2016 contract: the last business day of the second month
    before delivery; if that is the business day before Christmas or New
    Year's Day, the business day before it instead.

    Before (to the February 2016 contract): the business day before the 15th
    calendar day before the first day of the delivery month, the 15th day
    first moved back to a business day if it is not one (ICE Brent contract
    rules before the 2016 change). February 2016 expired on 14 January 2016.
    """
    if (year, month) < (2016, 3):
        d15 = date(year, month, 1) - timedelta(days=15)
        while not cal.is_business_day(d15):
            d15 -= timedelta(days=1)
        return cal.add_business_days(d15, -1)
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


def uk_gas_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    """Two UK business days before the first calendar day of the delivery month (ICE TTF and NBP)."""
    return cal.add_business_days(date(year, month, 1), -2)


def eua_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    """Last Monday of the month; while that Monday or any of the four days after it is a UK bank
    holiday, the Monday before (ICE EUA futures)."""
    monday = month_end(year, month)
    monday -= timedelta(days=monday.weekday())
    while not all(cal.is_business_day(monday + timedelta(days=k)) for k in range(5)):
        monday -= timedelta(days=7)
    return monday


def last_day_power_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    """One business day before the last calendar day of the delivery month (ICE Endex power months)."""
    return cal.add_business_days(month_end(year, month), -1)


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

# Europe. TTF: 1 MW of continuous delivery through the month. NBP: 1,000 therms a day. EUA: ICE symbol C,
# 1,000 allowances. German power: financially settled on the average DE-LU day-ahead price.
TFM = ContractSpec(
    "TFM", "Dutch TTF Natural Gas", "ICE Endex", TTF_GAS, UK, uk_gas_expiry, 1, "EUR/MWh", 0.005, "physical"
)
NBP = ContractSpec(
    "NBP", "UK NBP Natural Gas", "ICE Futures Europe", NBP_GAS, UK, uk_gas_expiry, 1_000, "GBp/therm", 0.01,
    "physical",
)  # fmt: skip
EUA = ContractSpec(
    "EUA", "EUA Futures", "ICE Futures Europe", EU_ALLOWANCE, UK, eua_expiry, 1_000, "EUR/tonne", 0.01,
    "physical",
)  # fmt: skip
GAB = ContractSpec(
    "GAB", "German Power Financial Base", "ICE Endex", GERMAN_POWER, ICE_EUROPE, last_day_power_expiry, 1,
    "EUR/MWh", 0.01, "financial",
)  # fmt: skip

from .metals_ags import METALS_AGS  # noqa: E402  (after the energy specs it extends)

SPECS: dict[str, ContractSpec] = {
    s.root: s for s in (CL, BZ, NG, HO, RB, ATW, NCF, TFM, NBP, EUA, GAB, *METALS_AGS)
}
