"""Engine base and the Black-76 formula every analytic engine builds on."""

import math
from typing import Any, ClassVar

from ..market import Market
from ..products import Kind


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black76(F: float, K: float, sigma: float, T: float, df: float, kind: Kind) -> float:
    """Black (1976) price of an option on a lognormal forward, discounted with df."""
    sign = 1.0 if kind == "call" else -1.0
    if T <= 0 or sigma <= 0 or K <= 0:
        return df * max(sign * (F - K), 0.0)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    return df * sign * (F * norm_cdf(sign * d1) - K * norm_cdf(sign * d2))


class Engine:
    """Prices the product types listed in SUPPORTS; anything else is a TypeError."""

    SUPPORTS: ClassVar[tuple[type, ...]] = ()

    def _check(self, product: Any) -> None:
        if not isinstance(product, self.SUPPORTS):
            raise TypeError(f"{type(self).__name__} cannot price {type(product).__name__}")

    def price(self, product: Any, market: Market) -> float:
        raise NotImplementedError
