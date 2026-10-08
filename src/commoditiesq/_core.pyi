import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]

def kalman_filter(
    y: F64, Z: F64, d: F64, A: F64, c: F64, Q: F64, h: F64, x0: F64, P0: F64
) -> tuple[float, F64]: ...
