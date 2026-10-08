"""Products: immutable descriptions of what is being priced. Engines (pricing/engines) price them."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

Kind = Literal["call", "put"]


def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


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
