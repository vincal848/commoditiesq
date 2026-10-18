"""Black-76: European options on futures."""

import math
from typing import Any

from scipy.optimize import brentq

from ..market import Market
from ..products import EuropeanOption, Future
from .base import Engine, black76, norm_cdf, norm_pdf


class Black76(Engine):
    SUPPORTS = (EuropeanOption, Future)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        if isinstance(product, Future):
            return market.forward(product.underlying)
        T = market.t(product.expiry)
        return black76(
            market.forward(product.underlying),
            product.strike,
            market.vol(product.underlying),
            T,
            market.discount(T) if T > 0 else 1.0,
            product.kind,
        )

    def greeks(self, product: EuropeanOption, market: Market) -> dict[str, float]:
        """Analytic delta, gamma and vega (per 1.0 of vol) with respect to the futures price."""
        self._check(product)
        F, K, sigma = market.forward(product.underlying), product.strike, market.vol(product.underlying)
        T = market.t(product.expiry)
        df = market.discount(T)
        sd = sigma * math.sqrt(max(T, 0.0))
        if sd == 0.0:
            # Expired or zero vol: the payoff is intrinsic, a step in F. Delta is the
            # step's side (half at the money), gamma and vega are zero away from the kink.
            itm = 0.5 if F == K else float(F > K)
            return {"delta": df * (itm if product.kind == "call" else itm - 1.0), "gamma": 0.0, "vega": 0.0}
        d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
        delta = df * (norm_cdf(d1) if product.kind == "call" else norm_cdf(d1) - 1.0)
        return {
            "delta": delta,
            "gamma": df * norm_pdf(d1) / (F * sd),
            "vega": df * F * norm_pdf(d1) * math.sqrt(T),
        }

    def implied_vol(self, product: EuropeanOption, market: Market, price: float) -> float:
        """The Black vol that reproduces `price` (Brent's method on [1e-6, 5])."""
        lo, hi = 1e-6, 5.0

        def gap(sigma: float) -> float:
            return (
                self.price(
                    product, market.bumped(vol=(product.underlying, sigma - market.vol(product.underlying)))
                )
                - price
            )

        if gap(lo) > 0 or gap(hi) < 0:
            raise ValueError(f"no implied vol in [{lo}, {hi}] reproduces price {price}")
        return float(brentq(gap, lo, hi, xtol=1e-12))
