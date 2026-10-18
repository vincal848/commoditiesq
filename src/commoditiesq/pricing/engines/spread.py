"""Spread options on two futures: Margrabe (exact, zero strike) and Kirk (approximation, any strike).

References: Margrabe (1978), "The Value of an Option to Exchange One Asset for
Another", J. Finance 33(1); Kirk (1995), "Correlation in the Energy Markets".
"""

import math
from typing import Any

from ..market import Market
from ..products import SpreadOption, TollingAgreement
from .base import Engine, black76


def _legs(product: SpreadOption, market: Market) -> tuple[float, float, float, float, float, float]:
    F1 = market.forward(product.long, on=product.expiry)
    F2 = product.ratio * market.forward(product.short, on=product.expiry)
    # Spread options have no single strike per leg: each leg's at-the-money vol at expiry.
    s1 = market.vol(product.long, expiry=product.expiry, forward=F1)
    s2 = market.vol(product.short, expiry=product.expiry, forward=F2 / product.ratio)
    rho = market.corr(product.long, product.short)
    T = market.t(product.expiry)
    return F1, F2, s1, s2, rho, T


def _with_parity(call: float, product: SpreadOption, F1: float, F2: float, df: float) -> float:
    """Put from call: max(K - X, 0) = max(X - K, 0) - (X - K), X = F1 - F2, K = strike."""
    return call if product.kind == "call" else call - df * (F1 - F2 - product.strike)


class Margrabe(Engine):
    """Exchange option: max(F_long - ratio F_short, 0). Exact under correlated lognormal futures."""

    SUPPORTS = (SpreadOption,)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        if product.strike != 0:
            raise ValueError("Margrabe prices zero strike spreads only; use Kirk for a strike")
        F1, F2, s1, s2, rho, T = _legs(product, market)
        sigma = math.sqrt(max(s1 * s1 - 2 * rho * s1 * s2 + s2 * s2, 0.0))
        df = market.discount(T)
        call = black76(F1, F2, sigma, T, df, "call")
        return _with_parity(call, product, F1, F2, df)


class Kirk(Engine):
    """Kirk's approximation: treat F_short + strike as one lognormal asset with adjusted vol.

    Also prices a TollingAgreement as its strip of daily spark spread options.
    """

    SUPPORTS = (SpreadOption, TollingAgreement)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        if isinstance(product, TollingAgreement):
            product.require_no_start_cost("Kirk")
            return product.mwh_per_day * sum(self.price(o, market) for o in product.options())
        F1, F2, s1, s2, rho, T = _legs(product, market)
        K = product.strike
        S = F2 + K
        w = F2 / S
        sigma = math.sqrt(max(s1 * s1 - 2 * rho * s1 * s2 * w + (s2 * w) ** 2, 0.0))
        df = market.discount(T)
        call = black76(F1, S, sigma, T, df, "call")
        return _with_parity(call, product, F1, F2, df)
