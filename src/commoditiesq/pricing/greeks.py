"""Greeks for any engine by bump-and-reprice (central differences)."""

from typing import Any

from .engines.base import Engine
from .market import Market

REL_FORWARD_BUMP = 1e-4
VOL_BUMP = 1e-4


def greeks(engine: Engine, product: Any, market: Market) -> dict[str, float]:
    """Delta and gamma per underlying forward, vega per underlying vol (per 1.0 of vol).

    Keys are plain (delta, gamma, vega) for single-underlying products and
    suffixed with the underlying (delta_PJM, ...) otherwise.
    """
    names = product.underlyings
    base = engine.price(product, market)
    out: dict[str, float] = {}
    for name in names:
        suffix = "" if len(names) == 1 else f"_{name}"
        h = REL_FORWARD_BUMP * (abs(market.level(name)) or 1.0)
        up = engine.price(product, market.bumped(forward=(name, h)))
        down = engine.price(product, market.bumped(forward=(name, -h)))
        out[f"delta{suffix}"] = (up - down) / (2 * h)
        out[f"gamma{suffix}"] = (up - 2 * base + down) / (h * h)
        vu = engine.price(product, market.bumped(vol=(name, VOL_BUMP)))
        vd = engine.price(product, market.bumped(vol=(name, -VOL_BUMP)))
        out[f"vega{suffix}"] = (vu - vd) / (2 * VOL_BUMP)
    return out
