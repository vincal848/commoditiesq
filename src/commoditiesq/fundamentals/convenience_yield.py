"""Convenience yield implied by a forward curve, from cost of carry:

    F(T) = S exp((r + u - y) T)   =>   y = r + u - ln(F / S) / T

r: financing rate, u: storage cost (both continuously compounded, per year).
Times are to each contract's first delivery day.
"""

import numpy as np
import polars as pl

from ..curves import ForwardCurve


def _tau(curve: ForwardCurve) -> np.ndarray:
    return (curve.delivery_start - np.datetime64(curve.asof, "D")).astype(np.float64) / 365.0


def implied_convenience_yield(
    curve: ForwardCurve, spot: float, rate: float, storage_cost: float = 0.0
) -> pl.DataFrame:
    """Spot-to-contract convenience yield for each period that starts after asof."""
    tau = _tau(curve)
    ahead = tau > 0
    y = rate + storage_cost - np.log(curve.price[ahead] / spot) / tau[ahead]
    return pl.DataFrame(
        {
            "label": [lbl for lbl, keep in zip(curve.labels, ahead, strict=True) if keep],
            "tau": tau[ahead],
            "forward": curve.price[ahead],
            "convenience_yield": y,
        }
    )


def spread_convenience_yield(curve: ForwardCurve, rate: float, storage_cost: float = 0.0) -> pl.DataFrame:
    """Convenience yield between consecutive contracts; needs no spot price:

    y = r + u - ln(F_far / F_near) / (T_far - T_near)
    """
    tau = _tau(curve)
    near, far = curve.price[:-1], curve.price[1:]
    dt = tau[1:] - tau[:-1]
    return pl.DataFrame(
        {
            "near": list(curve.labels[:-1]),
            "far": list(curve.labels[1:]),
            "tau_near": tau[:-1],
            "tau_far": tau[1:],
            "convenience_yield": rate + storage_cost - np.log(far / near) / dt,
        }
    )
