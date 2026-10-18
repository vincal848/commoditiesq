"""Black-76: European options on futures."""

import math
from datetime import date
from typing import Any

import polars as pl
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
        F = market.forward(product.underlying)
        return black76(
            F,
            product.strike,
            market.vol(product.underlying, product.strike, product.expiry, F),
            T,
            market.discount(T) if T > 0 else 1.0,
            product.kind,
        )

    def greeks(self, product: EuropeanOption, market: Market) -> dict[str, float]:
        """Analytic delta, gamma and vega (per 1.0 of vol) with respect to the futures price.

        At the option's own vol held fixed (sticky strike). Bump Greeks (pricing.greeks) on a
        market with a surface move the smile with the forward, as the surface is in moneyness.
        """
        self._check(product)
        F, K = market.forward(product.underlying), product.strike
        sigma = market.vol(product.underlying, K, product.expiry, F)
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
        """The Black vol that reproduces `price` (Brent's method on [1e-6, 5]). Uses the
        market's forward, rate and dates only, not its vols."""
        self._check(product)
        lo, hi = 1e-6, 5.0
        F, T = market.forward(product.underlying), market.t(product.expiry)
        df = market.discount(T) if T > 0 else 1.0

        def gap(sigma: float) -> float:
            return black76(F, product.strike, sigma, T, df, product.kind) - price

        if gap(lo) > 0 or gap(hi) < 0:
            raise ValueError(f"no implied vol in [{lo}, {hi}] reproduces price {price}")
        return float(brentq(gap, lo, hi, xtol=1e-12))


def implied_vols(quotes: pl.DataFrame, asof: date, rate: float) -> pl.DataFrame:
    """Add a `vol` column to option quotes: the Black-76 vol of each `price`.

    quotes: expiry, strike, forward, price and kind ("call"/"put"); the shape VolSurface.calibrate
    takes once `vol` is added. Quotes no vol can reproduce (below intrinsic, say) get null.
    """
    need = {"expiry", "strike", "forward", "price", "kind"}
    if not need <= set(quotes.columns):
        raise ValueError(f"quotes need columns {sorted(need)}")
    engine = Black76()
    vols: list[float | None] = []
    for expiry, strike, forward, price, kind in quotes.select(
        "expiry", "strike", "forward", "price", "kind"
    ).iter_rows():
        m = Market(asof=asof, rate=rate, forwards={"X": float(forward)})
        try:
            vols.append(engine.implied_vol(EuropeanOption("X", float(strike), expiry, kind), m, float(price)))
        except ValueError:
            vols.append(None)
    return quotes.with_columns(pl.Series("vol", vols, dtype=pl.Float64))
