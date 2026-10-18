import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]

def hamilton_filter(logeta: F64, P: F64, pi0: F64) -> tuple[float, F64]: ...
def lsmc_inventory(
    S: F64,
    F0: F64,
    df: F64,
    v: F64,
    up: npt.NDArray[np.int64],
    down: npt.NDArray[np.int64],
    lo: npt.NDArray[np.int64],
    hi: npt.NDArray[np.int64],
    i0: int,
    cost_in: float,
    cost_out: float,
    degree: int,
    ridge: float,
    trade: float,
    buy: float,
    pay: F64,
) -> F64: ...
def kalman_filter(
    y: F64, Z: F64, d: F64, A: F64, c: F64, Q: F64, h: F64, x0: F64, P0: F64
) -> tuple[float, F64]: ...
