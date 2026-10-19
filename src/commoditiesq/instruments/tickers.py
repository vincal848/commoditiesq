"""Read vendor contract codes, and add contracts the library does not list.

parse_ticker understands
    exchange codes      CLZ24, CLZ4, CLZ2024, ZCH25 (root, CME month letter, year)
    Bloomberg           "CLZ4 Comdty", "C Z4 Comdty" (the root is space-padded to two
                        characters), generic "CL1 Comdty" (the nearest contract, position 1)
    Refinitiv RICs      "LCOZ4", "CLZ24", continuations "CLc1", "LCOc2"
and maps vendor roots to this library's (Bloomberg CO and Refinitiv LCO are ICE Brent, BZ here;
Bloomberg C is CBOT corn, ZC here). The maps are defaults: pass roots= to add or override, for
example a desk's own codes.

One-digit years ("CLZ4") are ambiguous by decade; with asof they resolve to the first such year
not more than one year before asof (a contract quoted in 2026 as Z4 is December 2034, unless
it is within a year back), without asof to the 2020s.

register_spec adds a ContractSpec to the registry the backtests, curves, desk tools and data
adapters read, so a contract not shipped with the library works everywhere.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

from .contract import MONTH_CODES, ContractSpec
from .products import SPECS

Style = Literal["auto", "exchange", "bloomberg", "refinitiv"]

# Vendor root -> library root. Only roots that differ, or that the vendor spells differently.
BLOOMBERG_ROOTS: dict[str, str] = {
    "CO": "BZ",  # ICE Brent
    "XB": "RB",  # RBOB gasoline
    "C": "ZC",  # CBOT corn
    "S": "ZS",  # CBOT soybeans
    "W": "ZW",  # CBOT wheat
}
REFINITIV_ROOTS: dict[str, str] = {
    "LCO": "BZ",  # ICE Brent
    "C": "ZC",
    "S": "ZS",
    "W": "ZW",
}


@dataclass(frozen=True)
class Ticker:
    """A parsed code: root (the library's), and either year and month (a contract) or
    position (a generic: 1 is the nearest contract)."""

    root: str
    year: int | None = None
    month: int | None = None
    position: int | None = None

    @property
    def code(self) -> str:
        """The library's contract code (CLZ24); generics raise."""
        if self.year is None or self.month is None:
            raise ValueError(f"{self.root} position {self.position} is a generic ticker, not a contract")
        return f"{self.root}{MONTH_CODES[self.month - 1]}{self.year % 100:02d}"


_CONTRACT = re.compile(r"^(?P<root>[A-Z0-9]{1,4}?) ?(?P<month>[FGHJKMNQUVXZ])(?P<year>\d{1,4})$")
_GENERIC_BBG = re.compile(r"^(?P<root>[A-Z0-9]{1,4}?) ?(?P<pos>\d{1,2})$")
_GENERIC_RIC = re.compile(r"^(?P<root>[A-Z0-9]{1,4})c(?P<pos>\d{1,2})$")


def _year(digits: str, asof: date | None) -> int:
    n = int(digits)
    if len(digits) == 4:
        return n
    if len(digits) == 2:
        return 2000 + n if n < 80 else 1900 + n
    if len(digits) != 1:
        raise ValueError(f"a contract year has 1, 2 or 4 digits, not {digits!r}")
    if asof is None:
        return 2020 + n
    ref = asof.year
    decade = ref - ref % 10
    year = decade + n
    if year < ref - 1:
        year += 10
    elif year > ref + 8:
        year -= 10
    return year


def parse_ticker(
    ticker: str, asof: date | None = None, style: Style = "auto", roots: Mapping[str, str] | None = None
) -> Ticker:
    """Parse an exchange, Bloomberg or Refinitiv futures code (see the module docstring)."""
    text = ticker.strip()
    if style in ("auto", "bloomberg") and text.upper().endswith(" COMDTY"):
        text, style = text[: -len(" COMDTY")].rstrip(), "bloomberg"
    if style == "auto":
        style = "refinitiv" if _GENERIC_RIC.match(text) or text.startswith("LCO") else "exchange"
    table = {**(BLOOMBERG_ROOTS if style == "bloomberg" else REFINITIV_ROOTS if style == "refinitiv" else {}),
             **(roots or {})}  # fmt: skip

    def root(raw: str) -> str:
        r = raw.strip()
        return table.get(r, r)

    if style == "refinitiv" and (g := _GENERIC_RIC.match(text)):
        return Ticker(root(g["root"]), position=int(g["pos"]))
    if m := _CONTRACT.match(text.upper()):
        return Ticker(root(m["root"]), _year(m["year"], asof), MONTH_CODES.index(m["month"]) + 1)
    if style == "bloomberg" and (g := _GENERIC_BBG.match(text.upper())):
        return Ticker(root(g["root"]), position=int(g["pos"]))
    raise ValueError(f"cannot read {ticker!r} as a futures code")


def register_spec(spec: ContractSpec, replace: bool = False) -> ContractSpec:
    """Add `spec` to the contract registry (instruments.SPECS) under its root."""
    if spec.root in SPECS and not replace:
        raise ValueError(f"{spec.root} is already registered (replace=True to swap it)")
    SPECS[spec.root] = spec
    return spec
