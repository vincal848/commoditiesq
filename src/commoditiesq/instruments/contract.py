"""Commodities, futures contract specifications and individual contracts."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal

from .calendars import TradingCalendar, month_end, shift_month

Family = Literal["crude", "refined", "natgas", "power", "coal", "emissions", "metals", "grains", "softs"]
MONTH_CODES = "FGHJKMNQUVXZ"
ALL_MONTHS = tuple(range(1, 13))
# Quote currencies in hundredths: US cents (grains, softs) and pence (NBP).
_SUBUNITS = {"USc": ("USD", 0.01), "GBp": ("GBP", 0.01)}


def quote_currency(price_unit: str) -> tuple[str, float]:
    """(currency, units of it per unit of quoted price) of a price unit: ("USD", 0.01) for
    "USc/bu", ("GBP", 0.01) for "GBp/therm", ("EUR", 1.0) for "EUR/MWh"."""
    quote = price_unit.split("/")[0]
    return _SUBUNITS.get(quote, (quote, 1.0))


ExpiryRule = Callable[[int, int, TradingCalendar], date]


@dataclass(frozen=True)
class Commodity:
    name: str
    family: Family
    unit: str  # physical unit, e.g. "bbl", "MMBtu", "MWh"
    currency: str = "USD"


@dataclass(frozen=True)
class ContractSpec:
    """A futures product: what one contract is and when each month expires.

    `expiry(year, month, calendar)` returns the last trading day of the contract
    delivering in (year, month).
    """

    root: str
    name: str
    exchange: str
    commodity: Commodity
    calendar: TradingCalendar
    expiry: ExpiryRule
    size: float
    price_unit: str  # e.g. "USD/bbl", "USc/bu" (cents), "GBp/therm" (pence)
    tick: float
    settlement: Literal["physical", "financial"]
    months: tuple[int, ...] = ALL_MONTHS  # listed delivery months (corn: 3, 5, 7, 9, 12)

    @property
    def currency(self) -> str:
        """The currency the price is quoted in, at the unit (USD for a price in cents)."""
        return quote_currency(self.price_unit)[0]

    @property
    def price_scale(self) -> float:
        """Currency units per unit of quoted price: 0.01 for cents and pence, else 1."""
        return quote_currency(self.price_unit)[1]

    @property
    def point_value(self) -> float:
        """Value in `currency` of a one-unit price move on one contract (size x price_scale):
        5,000 bu of corn quoted in cents is worth $50 per cent of price."""
        return self.size * self.price_scale

    def contract(self, year: int, month: int) -> "Contract":
        if month not in self.months:
            raise ValueError(f"{self.root} lists no month {month}; listed months: {self.months}")
        return Contract(self, year, month)

    def active(self, asof: date, count: int) -> list["Contract"]:
        """The next `count` listed contracts still trading on `asof` (front month first)."""
        year, month = asof.year, asof.month
        out: list[Contract] = []
        while len(out) < count:
            if month in self.months:
                c = self.contract(year, month)
                if c.expiry >= asof:
                    out.append(c)
            year, month = shift_month(year, month, 1)
        return out


@dataclass(frozen=True)
class Contract:
    spec: ContractSpec
    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError(f"month must be 1-12, got {self.month}")

    @property
    def code(self) -> str:
        """Exchange code, e.g. CLZ26."""
        return f"{self.spec.root}{MONTH_CODES[self.month - 1]}{self.year % 100:02d}"

    @property
    def expiry(self) -> date:
        return self.spec.expiry(self.year, self.month, self.spec.calendar)

    @property
    def delivery_start(self) -> date:
        return date(self.year, self.month, 1)

    @property
    def delivery_end(self) -> date:
        return month_end(self.year, self.month)
