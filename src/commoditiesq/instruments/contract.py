"""Commodities, futures contract specifications and individual contracts."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal

from .calendars import TradingCalendar, month_end, shift_month

Family = Literal["crude", "refined", "natgas", "power", "coal", "emissions"]
MONTH_CODES = "FGHJKMNQUVXZ"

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
    price_unit: str  # e.g. "USD/bbl"
    tick: float
    settlement: Literal["physical", "financial"]

    def contract(self, year: int, month: int) -> "Contract":
        return Contract(self, year, month)

    def active(self, asof: date, count: int) -> list["Contract"]:
        """The next `count` contracts still trading on `asof` (front month first)."""
        year, month = asof.year, asof.month
        out: list[Contract] = []
        while len(out) < count:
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
