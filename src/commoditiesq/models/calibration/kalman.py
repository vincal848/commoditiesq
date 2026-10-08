"""Python entry point to the C++ Kalman filter (cpp/src/kalman.cpp)."""

import numpy as np
import numpy.typing as npt

from ..._core import kalman_filter as _kalman_filter

F64 = npt.NDArray[np.float64]


def kalman_filter(
    y: npt.ArrayLike,
    Z: npt.ArrayLike,
    d: npt.ArrayLike,
    A: npt.ArrayLike,
    c: npt.ArrayLike,
    Q: npt.ArrayLike,
    h: npt.ArrayLike,
    x0: npt.ArrayLike,
    P0: npt.ArrayLike,
) -> tuple[float, F64]:
    """Log-likelihood and filtered states of a linear Gaussian state space model.

        x_t  = A_t x_{t-1} + c_t + eta_t,   eta_t ~ N(0, Q_t)   (t >= 1)
        y_ti = d_ti + Z_ti . x_t + eps_ti,  eps_ti ~ N(0, h_i)

    Shapes: y, d (T, m); Z (T, m, k); A, Q (T, k, k); c (T, k); h (m,);
    x0 (k,); P0 (k, k). NaN in y marks a missing observation.
    """

    def f64(a: npt.ArrayLike) -> F64:
        return np.ascontiguousarray(a, dtype=np.float64)

    return _kalman_filter(f64(y), f64(Z), f64(d), f64(A), f64(c), f64(Q), f64(h), f64(x0), f64(P0))
