"""Allowance prices from auction to auction: a log random walk held above the program's floor.

Below the reserve price no allowances are sold, so the floor is hard. The CCR
is not a cap: of RGGI's eight CCR releases, five cleared above the trigger
because the reserve was too small. trigger_probability reports how often
simulated prices cross a trigger instead.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class FlooredRandomWalk:
    mu: float  # drift of the log price per auction
    sigma: float  # volatility per auction
    n_obs: int  # returns the fit used

    @classmethod
    def fit(cls, prices: npt.ArrayLike, floors: npt.ArrayLike) -> "FlooredRandomWalk":
        """Moments of log returns between consecutive auctions, leaving out any return that starts or
        ends at the floor (a floored price is censored: it hides how far the market would have fallen)."""
        p, f = np.asarray(prices, dtype=np.float64), np.asarray(floors, dtype=np.float64)
        free = p > f + 1e-9
        keep = free[:-1] & free[1:]
        r = np.diff(np.log(p))[keep]
        if r.size < 2:
            raise ValueError("need at least two returns away from the floor")
        return cls(float(r.mean()), float(r.std(ddof=1)), int(r.size))

    def simulate(self, last: float, floors: npt.ArrayLike, n_paths: int, rng: np.random.Generator) -> F64:
        """(n_paths, len(floors)) prices at the next auctions, each at or above that auction's floor."""
        f = np.asarray(floors, dtype=np.float64)
        shocks = self.mu + self.sigma * rng.standard_normal((n_paths, f.size))
        out = np.empty((n_paths, f.size))
        price = np.full(n_paths, float(last))
        for k in range(f.size):
            price = np.maximum(price * np.exp(shocks[:, k]), f[k])
            out[:, k] = price
        return out


def trigger_probability(paths: npt.ArrayLike, triggers: Sequence[float | None]) -> float:
    """Share of paths that reach a trigger at any of the auctions (None: no trigger that auction)."""
    p = np.asarray(paths, dtype=np.float64)
    t = np.array([np.inf if x is None else x for x in triggers])
    return float((p >= t).any(axis=1).mean())
