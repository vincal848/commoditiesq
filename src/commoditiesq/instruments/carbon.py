"""RGGI price controls: auction reserve price, cost containment (CCR) and emissions containment (ECR)
reserve trigger prices, per year.

Each schedule compounds a percentage from a base and rounds to the cent every year, as the Model Rule
does (2017 Model Rule through 2026; 2025 Model Rule from 2027, when the ECR is replaced by a higher
reserve price and the CCR gets a second tier). Before 2014 the reserve price was $1.86, then indexed
to inflation (2011-2013).
"""

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal


def _chain(base: str, rate: str, years: int) -> float:
    """base grown by rate for `years` years, rounded to the cent after each year."""
    price = Decimal(base)
    for _ in range(years):
        price = (price * (1 + Decimal(rate))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(price)


@dataclass(frozen=True)
class RggiSchedule:
    last_year: int = 2037  # the 2025 Model Rule schedules run through 2037

    def _check(self, year: int) -> None:
        if not 2008 <= year <= self.last_year:
            raise ValueError(f"RGGI schedules cover 2008-{self.last_year}, not {year}")

    def reserve_price(self, year: int) -> float:
        """Minimum price at which allowances are sold (USD per short ton CO2)."""
        self._check(year)
        if year >= 2027:
            return _chain("9.00", "0.07", year - 2027)
        if year >= 2014:
            return _chain("2.00", "0.025", year - 2014)
        return {2011: 1.89, 2012: 1.93, 2013: 1.98}.get(year, 1.86)

    def ccr_trigger(self, year: int, tier: int = 1) -> float | None:
        """Price above which the cost containment reserve is released; None before 2014 (tier 1) or 2027
        (tier 2)."""
        self._check(year)
        if tier == 2:
            return _chain("29.25", "0.07", year - 2027) if year >= 2027 else None
        if year >= 2027:
            return _chain("19.50", "0.07", year - 2027)
        if year >= 2021:
            return _chain("13.00", "0.07", year - 2021)
        if year >= 2017:
            return _chain("10.00", "0.025", year - 2017)
        return {2014: 4.0, 2015: 6.0, 2016: 8.0}.get(year)

    def ecr_trigger(self, year: int) -> float | None:
        """Price below which emissions containment reserve allowances are withheld (2021-2026 only)."""
        self._check(year)
        return _chain("6.00", "0.07", year - 2021) if 2021 <= year <= 2026 else None


RGGI = RggiSchedule()
