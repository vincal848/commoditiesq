"""Linear products: fixed-for-floating commodity swaps, valued off the forward curve."""

from typing import Any

from ..market import Market
from ..products import CommoditySwap
from .base import Engine


class SwapValue(Engine):
    """Discounted expected payoff of a CommoditySwap: df(payment) x (average of the set
    fixings and the forwards on the fixings still to come - fixed). Exact: the payoff is
    linear in the forwards, so no vol enters."""

    SUPPORTS = (CommoditySwap,)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        future = product.check(market.asof)
        n = len(product.fixings)
        known = sum(product.past_fixings)
        expected = sum(market.forward(product.underlying, on=d) for d in future)
        T = market.t(product.pays_on)
        if T < 0:
            return 0.0  # paid
        return float(market.discount(T) * ((known + expected) / n - product.fixed))
