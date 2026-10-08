"""Market: the data an engine prices against (forwards, vols, correlations, rate)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date

from ..curves import ForwardCurve

DAYS_PER_YEAR = 365.0


@dataclass(frozen=True, eq=False)
class Market:
    """A pricing snapshot. Immutable: bumped() returns a new Market.

    forwards: a single forward/futures price per underlying.
    curves: a ForwardCurve per underlying, used when a product needs the
        forward for a particular delivery date (e.g. APO fixings on a spot index).
    vols: Black (lognormal) volatility per underlying.
    correlations: keyed by pairs of underlying names, in either order.
    rate: continuously compounded discount rate.
    """

    asof: date
    rate: float
    forwards: Mapping[str, float] = field(default_factory=dict)
    vols: Mapping[str, float] = field(default_factory=dict)
    correlations: Mapping[tuple[str, str], float] = field(default_factory=dict)
    curves: Mapping[str, ForwardCurve] = field(default_factory=dict)

    def t(self, d: date) -> float:
        """Year fraction from asof to d (ACT/365)."""
        return (d - self.asof).days / DAYS_PER_YEAR

    def discount(self, T: float) -> float:
        return math.exp(-self.rate * max(T, 0.0))

    def forward(self, name: str, on: date | None = None) -> float:
        if on is not None and name in self.curves:
            return float(self.curves[name].at(on)[0])
        try:
            return float(self.forwards[name])
        except KeyError:
            raise KeyError(f"no forward for {name!r}") from None

    def vol(self, name: str) -> float:
        try:
            return float(self.vols[name])
        except KeyError:
            raise KeyError(f"no vol for {name!r}") from None

    def corr(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        for key in ((a, b), (b, a)):
            if key in self.correlations:
                return float(self.correlations[key])
        raise KeyError(f"no correlation for {a!r} and {b!r}")

    def bumped(
        self, forward: tuple[str, float] | None = None, vol: tuple[str, float] | None = None
    ) -> "Market":
        """A copy with one forward and/or one vol shifted by an absolute amount."""
        forwards, vols = dict(self.forwards), dict(self.vols)
        if forward is not None:
            forwards[forward[0]] = self.forward(forward[0]) + forward[1]
        if vol is not None:
            vols[vol[0]] = self.vol(vol[0]) + vol[1]
        return replace(self, forwards=forwards, vols=vols)
