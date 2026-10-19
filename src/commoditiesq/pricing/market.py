"""Market: the data an engine prices against (forwards, vols, correlations, rate)."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date

from ..curves import DiscountCurve, ForwardCurve
from .vol import VolSurface

DAYS_PER_YEAR = 365.0


@dataclass(frozen=True, eq=False)
class Market:
    """A pricing snapshot. Immutable: bumped() returns a new Market.

    forwards: a single forward/futures price per underlying.
    curves: a ForwardCurve per underlying, used when a product needs the
        forward for a particular delivery date (e.g. APO fixings on a spot index).
    vols: Black (lognormal) volatility per underlying, flat in strike and expiry.
    surfaces: a VolSurface per underlying (smile and term structure). Engines read it when
        they say which expiry (and strike) they need; see vol().
    correlations: keyed by pairs of underlying names, in either order.
    rate: continuously compounded discount rate, used when there is no discount_curve.
    discount_curve: zero rates by maturity; when given, discount() reads it.
    fx: US dollars per unit of each currency ({"EUR": 1.08, "GBP": 1.27}); USD is always 1.
        Engines price in the contract's own currency; positions convert with fx_rate().
    """

    asof: date
    rate: float
    forwards: Mapping[str, float] = field(default_factory=dict)
    vols: Mapping[str, float] = field(default_factory=dict)
    correlations: Mapping[tuple[str, str], float] = field(default_factory=dict)
    curves: Mapping[str, ForwardCurve] = field(default_factory=dict)
    surfaces: Mapping[str, VolSurface] = field(default_factory=dict)
    discount_curve: DiscountCurve | None = None
    fx: Mapping[str, float] = field(default_factory=dict)

    def t(self, d: date) -> float:
        """Year fraction from asof to d (ACT/365)."""
        return (d - self.asof).days / DAYS_PER_YEAR

    def discount(self, T: float) -> float:
        """Discount factor to T years from asof: the discount curve if there is one, else the rate."""
        if self.discount_curve is not None:
            return self.discount_curve.discount(T)
        return math.exp(-self.rate * max(T, 0.0))

    def zero_rate(self, T: float) -> float:
        """Continuously compounded rate to T: from the curve, else `rate`."""
        if self.discount_curve is not None:
            return self.discount_curve.zero(T)
        return self.rate

    def fx_rate(self, currency: str) -> float:
        """US dollars per unit of `currency` (1.0 for USD)."""
        if currency == "USD":
            return 1.0
        try:
            return float(self.fx[currency])
        except KeyError:
            raise KeyError(f"no fx rate for {currency!r}") from None

    def forward(self, name: str, on: date | None = None) -> float:
        if on is not None and name in self.curves:
            return float(self.curves[name].at(on)[0])
        try:
            return float(self.forwards[name])
        except KeyError:
            raise KeyError(f"no forward for {name!r}") from None

    def vol(
        self,
        name: str,
        strike: float | None = None,
        expiry: date | None = None,
        forward: float | None = None,
    ) -> float:
        """Black vol for `name`.

        With a surface for `name` and an `expiry`, the surface's vol at `strike` (at the money,
        strike = forward, when no strike is given); `forward` defaults to the flat forward.
        Otherwise the flat vol.
        """
        if expiry is not None and name in self.surfaces:
            F = self.forward(name) if forward is None else forward
            return self.surfaces[name].vol(F if strike is None else strike, F, expiry)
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
        """A copy with one forward and/or one vol shifted by an absolute amount (a vol bump
        shifts the flat vol and every point of the surface).

        A forward bump is a parallel shift: it moves the flat forward and,
        when the underlying has one, every period of its curve, so engines
        that read `forward(name, on=...)` see the same bump.
        """
        forwards, vols, curves = dict(self.forwards), dict(self.vols), dict(self.curves)
        surfaces = dict(self.surfaces)
        if forward is not None:
            name, h = forward
            if name not in forwards and name not in curves:
                raise KeyError(f"no forward for {name!r}")
            if name in forwards:
                forwards[name] = float(forwards[name]) + h
            if name in curves:
                curves[name] = replace(curves[name], price=curves[name].price + h)
        if vol is not None:
            name, dv = vol
            if name not in vols and name not in surfaces:
                raise KeyError(f"no vol for {name!r}")
            if name in vols:
                vols[name] = float(vols[name]) + dv
            if name in surfaces:
                surfaces[name] = surfaces[name].shifted(dv)
        return replace(self, forwards=forwards, vols=vols, curves=curves, surfaces=surfaces)

    def level(self, name: str) -> float:
        """A representative forward level: the flat forward, else the curve's mean price."""
        if name in self.forwards:
            return float(self.forwards[name])
        if name in self.curves:
            return float(self.curves[name].price.mean())
        raise KeyError(f"no forward for {name!r}")
