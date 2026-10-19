"""Contract specifications for metals, grains and softs.

Each rule is quoted from the exchange's own specification:
- COMEX gold (GC) and copper (HG), silver (SI): trading terminates on the third last business
  day of the delivery month (CME gold fact card; COMEX rulebook chapters 111-113).
- LME copper and aluminium, monthly prompts only: the third Wednesday of the month, last
  trading two London business days before it. The LME's daily and weekly prompts out to three
  months are not modeled; these specs are the monthly third-Wednesday dates.
- CBOT corn, soybeans, wheat: no trading after the business day preceding the 15th calendar
  day of the delivery month (CBOT rulebook chapter 10, rule 10102.G for corn; the same rule in
  chapters 11 and 14).
- ICE sugar No. 11: last business day of the month preceding delivery.
- ICE coffee "C": one business day before last notice day, which is seven business days
  before the last business day of the delivery month. Cocoa: the same with ten.

Grains and softs are quoted in US cents (price_unit "USc/..."); ContractSpec.point_value
gives the dollar value of a price move.
"""

from datetime import date, timedelta

from .calendars import CME, UK, TradingCalendar
from .contract import Commodity, ContractSpec

GOLD = Commodity("Gold", "metals", "troy oz")
SILVER = Commodity("Silver", "metals", "troy oz")
COPPER = Commodity("Copper", "metals", "lb")
LME_COPPER = Commodity("LME copper grade A", "metals", "tonne")
LME_ALUMINIUM = Commodity("LME primary aluminium", "metals", "tonne")
CORN = Commodity("Corn", "grains", "bu")
SOYBEANS = Commodity("Soybeans", "grains", "bu")
WHEAT = Commodity("Chicago SRW wheat", "grains", "bu")
SUGAR = Commodity("Raw sugar (No. 11)", "softs", "lb")
COFFEE = Commodity("Arabica coffee (C)", "softs", "lb")
COCOA = Commodity("Cocoa", "softs", "tonne")


def third_last_business_day(year: int, month: int, cal: TradingCalendar) -> date:
    return cal.add_business_days(cal.last_business_day(year, month), -2)


def lme_third_wednesday(year: int, month: int, cal: TradingCalendar) -> date:
    """Two business days before the month's third Wednesday (the monthly prompt date)."""
    first = date(year, month, 1)
    third_wednesday = first + timedelta(days=(2 - first.weekday()) % 7 + 14)
    return cal.add_business_days(third_wednesday, -2)


def cbot_grain_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    return cal.add_business_days(date(year, month, 15), -1)


def sugar_expiry(year: int, month: int, cal: TradingCalendar) -> date:
    prev = date(year, month, 1) - timedelta(days=1)
    return cal.last_business_day(prev.year, prev.month)


def _before_last_notice(days: int):  # type: ignore[no-untyped-def]
    def rule(year: int, month: int, cal: TradingCalendar) -> date:
        last_notice = cal.add_business_days(cal.last_business_day(year, month), -days)
        return cal.add_business_days(last_notice, -1)

    rule.__doc__ = f"One business day before last notice day ({days} business days before the month's last)."
    return rule


coffee_expiry = _before_last_notice(7)
cocoa_expiry = _before_last_notice(10)

GC = ContractSpec(
    "GC", "COMEX Gold", "COMEX", GOLD, CME, third_last_business_day, 100, "USD/ozt", 0.10, "physical"
)
SI = ContractSpec(
    "SI", "COMEX Silver", "COMEX", SILVER, CME, third_last_business_day, 5_000, "USD/ozt", 0.005, "physical"
)
HG = ContractSpec(
    "HG", "COMEX Copper", "COMEX", COPPER, CME, third_last_business_day, 25_000, "USD/lb", 0.0005, "physical"
)
CA = ContractSpec(
    "CA",
    "LME Copper (monthly prompt)",
    "LME",
    LME_COPPER,
    UK,
    lme_third_wednesday,
    25,
    "USD/tonne",
    0.5,
    "physical",
)
AH = ContractSpec(
    "AH",
    "LME Aluminium (monthly prompt)",
    "LME",
    LME_ALUMINIUM,
    UK,
    lme_third_wednesday,
    25,
    "USD/tonne",
    0.5,
    "physical",
)
ZC = ContractSpec(
    "ZC",
    "CBOT Corn",
    "CBOT",
    CORN,
    CME,
    cbot_grain_expiry,
    5_000,
    "USc/bu",
    0.25,
    "physical",
    months=(3, 5, 7, 9, 12),
)
ZS = ContractSpec(
    "ZS",
    "CBOT Soybeans",
    "CBOT",
    SOYBEANS,
    CME,
    cbot_grain_expiry,
    5_000,
    "USc/bu",
    0.25,
    "physical",
    months=(1, 3, 5, 7, 8, 9, 11),
)
ZW = ContractSpec(
    "ZW",
    "CBOT Chicago SRW Wheat",
    "CBOT",
    WHEAT,
    CME,
    cbot_grain_expiry,
    5_000,
    "USc/bu",
    0.25,
    "physical",
    months=(3, 5, 7, 9, 12),
)
SB = ContractSpec(
    "SB",
    "ICE Sugar No. 11",
    "ICE Futures US",
    SUGAR,
    CME,
    sugar_expiry,
    112_000,
    "USc/lb",
    0.01,
    "physical",
    months=(3, 5, 7, 10),
)
KC = ContractSpec(
    "KC",
    "ICE Coffee C",
    "ICE Futures US",
    COFFEE,
    CME,
    coffee_expiry,
    37_500,
    "USc/lb",
    0.05,
    "physical",
    months=(3, 5, 7, 9, 12),
)
CC = ContractSpec(
    "CC",
    "ICE Cocoa",
    "ICE Futures US",
    COCOA,
    CME,
    cocoa_expiry,
    10,
    "USD/tonne",
    1.0,
    "physical",
    months=(3, 5, 7, 9, 12),
)

METALS_AGS = (GC, SI, HG, CA, AH, ZC, ZS, ZW, SB, KC, CC)
