"""Linear products: fixed-for-floating commodity swaps, valued off the forward curve."""

from typing import Any

from ..market import Market
from ..products import CommoditySwap, SwapOption
from .base import Engine, black76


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


class SwaptionBlack(Engine):
    """Black-76 on the swap's forward A (the average forward of its fixings): a call is worth
    df(payment) x Black(A, fixed, sigma, expiry), sigma the underlying's at-the-money vol at
    the option's expiry. Exact when the fixings' forwards move together with one vol (a
    parallel lognormal curve, the model risk.shocked and credit use); with a term structure of
    vols (TermVol), give the underlying the vol of the average."""

    SUPPORTS = (SwapOption,)

    def price(self, product: Any, market: Market) -> float:
        self._check(product)
        swap = product.swap
        A = sum(market.forward(swap.underlying, on=d) for d in swap.fixings) / len(swap.fixings)
        T = market.t(product.expiry)
        sigma = market.vol(swap.underlying, expiry=product.expiry, forward=A)
        df = market.discount(market.t(swap.pays_on))
        return black76(A, swap.fixed, sigma, T, df, product.kind)
