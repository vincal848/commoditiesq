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
) -> F64:
    """Value per path at level i0 of an inventory asset by least-squares Monte Carlo.

    See cpp/include/cq/lsmc.hpp for the arguments; tests/reference/lsmc.py is the oracle.
    """

    def f64(a: npt.ArrayLike) -> F64:
        return np.ascontiguousarray(a, dtype=np.float64)

    def i64(a: npt.ArrayLike) -> npt.NDArray[np.int64]:
        return np.ascontiguousarray(a, dtype=np.int64)

    return _lsmc_inventory(
        f64(S), f64(F0), f64(df), f64(v), i64(up), i64(down), i64(lo), i64(hi), int(i0),
        float(cost_in), float(cost_out), int(degree), float(ridge),
        float(trade), f64(np.zeros(np.shape(v)) if pay is None else pay),
    )  # fmt: skip
