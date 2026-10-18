"""Turnbull-Wakeman: average price options by moment matching.

The arithmetic average of lognormal fixings is approximated by a lognormal
with the same first two moments (Turnbull & Wakeman 1991, "A Quick Algorithm
for Pricing European Average Options", JFQA 26(3)). Fixings are of one
underlying driven by one Brownian motion, so Cov(ln F_i, ln F_j) =
sigma^2 min(t_i, t_j).
"""

import math
from typing import Any

from ..market import Market
from ..products import AveragePriceOption
from .base import Engine, black76


class TurnbullWakeman(Engine):
    SUPPORTS = (AveragePriceOption,)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        future = product.check(market.asof)
        n = len(product.fixings)
        known: float = sum(product.past_fixings) / n
        strike: float = product.strike - known  # the strike left for the unset fixings to beat
        T_pay = market.t(product.pays_on)
        df = market.discount(T_pay) if T_pay > 0 else 1.0
        sign = 1.0 if product.kind == "call" else -1.0
        if not future:
            return df * max(sign * (known - float(product.strike)), 0.0)

        F = [market.forward(product.underlying, on=d) for d in future]
        t = [max(market.t(d), 0.0) for d in future]
        M1 = sum(F) / n
        if strike <= 0:
            # A call is certain to finish in the money (a put certain to expire worthless).
            return df * (M1 - strike) if product.kind == "call" else 0.0
        # The smile enters at the strike, the forward average and the last fixing.
        sigma = market.vol(product.underlying, float(product.strike), future[-1], M1)
        M2 = sum(
            F[i] * F[j] * math.exp(sigma * sigma * min(t[i], t[j]))
            for i in range(len(F))
            for j in range(len(F))
        ) / (n * n)
        T = t[-1]
        sigma_avg = math.sqrt(max(math.log(M2 / (M1 * M1)), 0.0) / T) if T > 0 else 0.0
        return black76(M1, strike, sigma_avg, T, df, product.kind)
