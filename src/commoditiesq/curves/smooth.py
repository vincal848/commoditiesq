"""Maximum-smoothness forward curve, discrete form (Benth, Koekebakker & Ollmar 2007).

Daily forward values x minimize the squared second differences of x - prior,
subject to each contract's average over its delivery days equaling its price.
That is one sparse linear (KKT) system. With no prior the curve is as smooth as
the prices allow; a seasonal prior makes the smoothing apply to the deviation.
"""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

if TYPE_CHECKING:
    from .forward_curve import ForwardCurve

F64 = npt.NDArray[np.float64]


def smooth_daily(
    curve: "ForwardCurve", prior: npt.ArrayLike | None = None
) -> tuple[npt.NDArray[np.datetime64], F64]:
    """(days, values) from the first delivery day to the last; periods must be contiguous."""
    if np.any(curve.delivery_start[1:] != curve.delivery_end[:-1] + np.timedelta64(1, "D")):
        raise ValueError("smoothing needs contiguous delivery periods; the curve has a gap")
    days = np.arange(curve.delivery_start[0], curve.delivery_end[-1] + np.timedelta64(1, "D"))
    n, m = days.size, curve.price.size
    base = np.zeros(n) if prior is None else np.asarray(prior, dtype=np.float64)
    if base.shape != (n,):
        raise ValueError(f"prior must have one value per day ({n})")
    if m == 1:
        # Second differences do not penalize a slope, and one average cannot pin it, so the
        # system is singular. Take the flat deviation: the prior shifted to match the price.
        return days, base + (float(curve.price[0]) - float(base.mean()))

    rows, cols, vals = [], [], []
    for k, (start, end) in enumerate(zip(curve.delivery_start, curve.delivery_end, strict=True)):
        idx = np.flatnonzero((days >= start) & (days <= end))
        rows += [k] * idx.size
        cols += idx.tolist()
        vals += [1.0 / idx.size] * idx.size
    A = sp.csr_matrix((vals, (rows, cols)), shape=(m, n))
    D = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    H = (D.T @ D).tocsr()
    kkt = sp.bmat([[2 * H, A.T], [A, None]], format="csc")
    rhs = np.concatenate([2 * (H @ base), curve.price])
    solution = spsolve(kkt, rhs)
    return days, np.asarray(solution[:n], dtype=np.float64)
