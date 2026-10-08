"""Python entry point to the C++ Hamilton filter (cpp/src/hamilton.cpp)."""

import numpy as np
import numpy.typing as npt

from ..._core import hamilton_filter as _hamilton_filter

F64 = npt.NDArray[np.float64]


def hamilton_filter(logeta: npt.ArrayLike, P: npt.ArrayLike, pi0: npt.ArrayLike) -> tuple[float, F64]:
    """Log-likelihood and filtered regime probabilities (T, K) of a Markov regime-switching model.

    logeta (T, K): log density of each observation under each regime.
    P (K, K): P[i, j] = P(next regime j | current regime i). pi0 (K,): first regime's distribution.
    """

    def f64(a: npt.ArrayLike) -> F64:
        return np.ascontiguousarray(a, dtype=np.float64)

    return _hamilton_filter(f64(logeta), f64(P), f64(pi0))
