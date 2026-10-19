"""Products: immutable descriptions of what is being priced. Engines (pricing/engines) price them."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

Kind = Literal["call", "put"]


def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


@dataclass(frozen=True)
class Future:
    """A futures position, marked at the market's futures price (no premium, so no discounting)."""

    underlying: str

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.underlying,)


@dataclass(frozen=True)
class EuropeanOption:
    """Option on a futures (or forward) price, premium paid up front, exercised at expiry.

    futures_expiry: when the underlying futures contract itself expires. Only
    model-based engines need it (to know which point of the curve the option is on).
    """

    underlying: str
    strike: float
    expiry: date
    kind: Kind = "call"
    futures_expiry: date | None = None

    def __post_init__(self) -> None:
        _check_kind(self.kind)

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.underlying,)


@dataclass(frozen=True)
class AmericanOption:
    """Option on a futures price that can be exercised on any day up to expiry, as the listed
    CME energy options (CL, NG, HO, RB) are. Exercising receives the futures position at the
    strike, so a call is worth max(F - K, 0) at any time."""

    underlying: str
    strike: float
    expiry: date
    kind: Kind = "call"

    def __post_init__(self) -> None:
        _check_kind(self.kind)
        if self.strike <= 0:
            raise ValueError("strike must be > 0")

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.underlying,)


@dataclass(frozen=True)
class SpreadOption:
    """Payoff on max(F_long - ratio * F_short - strike, 0) for a call.

    Spark spread: long power, short gas, ratio = heat rate (MMBtu/MWh), strike = variable cost.
    Crack spread: long product, short crude, in consistent units.
    """

    long: str
    short: str
    ratio: float
    strike: float
    expiry: date
    kind: Kind = "call"

    def __post_init__(self) -> None:
        _check_kind(self.kind)
        if self.ratio <= 0:
            raise ValueError("ratio must be > 0")

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.long, self.short)


@dataclass(frozen=True)
class AveragePriceOption:
    """Average price option (APO): payoff on the arithmetic average of the fixings.

    Fixings dated before the valuation date are set; their values go in
    past_fixings, in order. A fixing on the valuation date is not yet set.
    Paid at `payment` (default: the last fixing date).
    """

    underlying: str
    strike: float
    fixings: tuple[date, ...]
    kind: Kind = "call"
    past_fixings: tuple[float, ...] = ()
    payment: date | None = None

    def __post_init__(self) -> None:
        _check_kind(self.kind)
        if not self.fixings:
            raise ValueError("fixings must not be empty")
        if any(b <= a for a, b in zip(self.fixings, self.fixings[1:], strict=False)):
            raise ValueError("fixings must be strictly increasing")

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.underlying,)

    @property
    def pays_on(self) -> date:
        return self.payment or self.fixings[-1]

    def check(self, asof: date) -> tuple[date, ...]:
        """The fixings still to come at `asof`; raises if past_fixings does not cover the rest."""
        past = [d for d in self.fixings if d < asof]
        if len(past) != len(self.past_fixings):
            raise ValueError(
                f"{len(past)} fixings are before {asof} but past_fixings has {len(self.past_fixings)}"
            )
        return tuple(d for d in self.fixings if d >= asof)


@dataclass(frozen=True)
class CommoditySwap:
    """Fixed-for-floating swap on one period: receives the arithmetic average of the fixings and
    pays `fixed`, per unit, at `payment` (default: the last fixing). A long swap gains when
    prices rise. A strip of monthly swaps is one CommoditySwap per month (swap_strip).

    Fixings before the valuation date go in past_fixings, in order, as for APOs."""

    underlying: str
    fixed: float
    fixings: tuple[date, ...]
    past_fixings: tuple[float, ...] = ()
    payment: date | None = None

    def __post_init__(self) -> None:
        if not self.fixings:
            raise ValueError("fixings must not be empty")
        if any(b <= a for a, b in zip(self.fixings, self.fixings[1:], strict=False)):
            raise ValueError("fixings must be strictly increasing")

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.underlying,)

    @property
    def pays_on(self) -> date:
        return self.payment or self.fixings[-1]

    def check(self, asof: date) -> tuple[date, ...]:
        """The fixings still to come at `asof`; raises if past_fixings does not cover the rest."""
        past = [d for d in self.fixings if d < asof]
        if len(past) != len(self.past_fixings):
            raise ValueError(
                f"{len(past)} fixings are before {asof} but past_fixings has {len(self.past_fixings)}"
            )
        return tuple(d for d in self.fixings if d >= asof)


@dataclass(frozen=True)
class SwapOption:
    """The right, at `expiry`, to enter `swap` (a call: receive the average, pay its fixed
    price; a put: the reverse). Every fixing must be after the expiry."""

    swap: CommoditySwap
    expiry: date
    kind: Kind = "call"

    def __post_init__(self) -> None:
        _check_kind(self.kind)
        if self.swap.fixings[0] <= self.expiry:
            raise ValueError("the swap's fixings must all be after the option's expiry")

    @property
    def underlyings(self) -> tuple[str, ...]:
        return self.swap.underlyings

    @property
    def underlying(self) -> str:
        return self.swap.underlying


def swap_strip(
    underlying: str, fixed: float, months: tuple[tuple[int, int], ...], business_days: bool = True
) -> list[CommoditySwap]:
    """One CommoditySwap per (year, month), fixing on every weekday of the month (or every
    day), paid on the last fixing."""
    out = []
    for year, month in months:
        first = date(year, month, 1)
        nxt = date(year + month // 12, month % 12 + 1, 1)
        days = [date.fromordinal(k) for k in range(first.toordinal(), nxt.toordinal())]
        if business_days:
            days = [d for d in days if d.weekday() < 5]
        out.append(CommoditySwap(underlying, fixed, tuple(days)))
    return out


@dataclass(frozen=True)
class StorageContract:
    """Gas storage: decide each day from start to end (inclusive) how much to inject or withdraw.

    Rates are per day; costs are per unit moved. The inventory must end at
    final_inventory exactly.

    Ratchets make a rate depend on how full the facility is: ((fraction, rate), ...) sets the
    daily rate from each fill fraction (inventory / capacity) up to the next breakpoint, for
    example withdrawal_ratchets=((0.0, 4.0), (0.3, 8.0)) halves withdrawal below 30% full.
    Below the first breakpoint the max_ rate applies. The rate is the one at the start of the
    day's level. fuel is the fraction of injected gas retained by the operator: raising the
    inventory by dv buys dv / (1 - fuel).
    """

    underlying: str
    start: date
    end: date
    capacity: float
    max_injection: float
    max_withdrawal: float
    initial_inventory: float = 0.0
    final_inventory: float = 0.0
    injection_cost: float = 0.0
    withdrawal_cost: float = 0.0
    injection_ratchets: tuple[tuple[float, float], ...] = ()
    withdrawal_ratchets: tuple[tuple[float, float], ...] = ()
    fuel: float = 0.0

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("end must not be before start")
        if self.capacity <= 0 or self.max_injection <= 0 or self.max_withdrawal <= 0:
            raise ValueError("capacity and rates must be > 0")
        for name in ("initial_inventory", "final_inventory"):
            if not 0 <= getattr(self, name) <= self.capacity:
                raise ValueError(f"{name} must be within [0, capacity]")
        if not 0 <= self.fuel < 1:
            raise ValueError("fuel must be in [0, 1)")
        for name in ("injection_ratchets", "withdrawal_ratchets"):
            points = getattr(self, name)
            fractions = [f for f, _ in points]
            if any(not 0 <= f <= 1 for f in fractions) or fractions != sorted(set(fractions)):
                raise ValueError(f"{name}: fractions must be increasing and within [0, 1]")
            if any(rate < 0 for _, rate in points):
                raise ValueError(f"{name}: rates must be >= 0")

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.underlying,)


@dataclass(frozen=True)
class SwingContract:
    """Right to buy `volume` at `strike` on up to max_exercises of the exercise dates,
    with at least min_exercises (a take-or-pay floor)."""

    underlying: str
    strike: float
    exercise_dates: tuple[date, ...]
    max_exercises: int
    min_exercises: int = 0
    volume: float = 1.0

    def __post_init__(self) -> None:
        if self.max_exercises < 1:
            raise ValueError("max_exercises must be >= 1")
        if not 0 <= self.min_exercises <= self.max_exercises:
            raise ValueError("min_exercises must be between 0 and max_exercises")
        if self.min_exercises > len(self.exercise_dates):
            raise ValueError("min_exercises exceeds the number of exercise dates")
        if any(b <= a for a, b in zip(self.exercise_dates, self.exercise_dates[1:], strict=False)):
            raise ValueError("exercise_dates must be strictly increasing")

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.underlying,)


@dataclass(frozen=True)
class TollingAgreement:
    """Rights to a plant's output: each day, run if power beats heat_rate x fuel + vom.

    Without start-up costs this is a strip of daily spark spread options on
    capacity_mw x hours_per_day MWh (Kirk, MonteCarlo). With a start_cost (paid
    each time the plant goes from off to on) the run decisions interact and
    only LSMC prices it. Minimum run times are not modelled.
    """

    power: str
    fuel: str
    heat_rate: float
    vom: float
    capacity_mw: float
    days: tuple[date, ...]
    hours_per_day: float = 16.0
    start_cost: float = 0.0
    initially_on: bool = False

    @property
    def underlyings(self) -> tuple[str, ...]:
        return (self.power, self.fuel)

    def require_no_start_cost(self, engine: str) -> None:
        if self.start_cost:
            raise ValueError(f"{engine} ignores start costs; price tolling with a start_cost by LSMC")

    @property
    def mwh_per_day(self) -> float:
        return self.capacity_mw * self.hours_per_day

    def options(self) -> list[SpreadOption]:
        return [SpreadOption(self.power, self.fuel, self.heat_rate, self.vom, d) for d in self.days]
