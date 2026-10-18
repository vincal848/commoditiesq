"""Python entry point to the C++ LSMC kernel (cpp/src/lsmc.cpp)."""

import numpy as np
import numpy.typing as npt

from ..._core import lsmc_inventory as _lsmc_inventory

F64 = npt.NDArray[np.float64]


def lsmc_inventory(
    S: npt.ArrayLike,
    F0: npt.ArrayLike,
    df: npt.ArrayLike,
    v: npt.ArrayLike,
    up: npt.ArrayLike,
    down: npt.ArrayLike,
    lo: npt.ArrayLike,
    hi: npt.ArrayLike,
    i0: int,
    cost_in: float,
    cost_out: float,
    degree: int,
    ridge: float,
    trade: float = 1.0,
    pay: npt.ArrayLike | None = None,
    buy: float = 1.0,
) -> F64:
    """Value per path at level i0 of an inventory asset by least-squares Monte Carlo.

    See cpp/include/cq/lsmc.hpp for the arguments; tests/reference/lsmc.py is the oracle.
    up and down are (T, L) step limits per day and level; a (T,) array applies to every level.
    """

    def f64(a: npt.ArrayLike) -> F64:
        return np.ascontiguousarray(a, dtype=np.float64)

    def i64(a: npt.ArrayLike) -> npt.NDArray[np.int64]:
        return np.ascontiguousarray(a, dtype=np.int64)

    L = np.shape(v)[0]

    def steps(a: npt.ArrayLike) -> npt.NDArray[np.int64]:
        x = i64(a)
        return i64(np.broadcast_to(x[:, None], (x.shape[0], L))) if x.ndim == 1 else x

    return _lsmc_inventory(
        f64(S), f64(F0), f64(df), f64(v), steps(up), steps(down), i64(lo), i64(hi), int(i0),
        float(cost_in), float(cost_out), int(degree), float(ridge),
        float(trade), float(buy), f64(np.zeros(np.shape(v)) if pay is None else pay),
    )  # fmt: skip
