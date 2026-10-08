"""ctypes binding to the C kernels in src/cq.c.

Build first with `make` (`mingw32-make` on Windows). The library is loaded from
this package directory, or from the path in the CQ_LIB environment variable.
"""

import ctypes as C
import os
import sys

import numpy as np

_NAME = "cq.dll" if sys.platform == "win32" else "libcq.so"
_PATH = os.environ.get("CQ_LIB", os.path.join(os.path.dirname(__file__), _NAME))

try:
    _lib = C.CDLL(_PATH)
except OSError as e:
    raise ImportError(f"C kernels not built ({_PATH}); run make") from e

_arr = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
_lib.cq_ss_log_paths.argtypes = [_arr, _arr, C.c_longlong, C.c_longlong] + [C.c_double] * 8 + [_arr]
_lib.cq_ss_log_paths.restype = None


def ss_log_paths(z1, z2, chi0, xi0, phi, m_chi, m_xi, l11, l21, l22):
    z1 = np.ascontiguousarray(z1, np.float64)
    z2 = np.ascontiguousarray(z2, np.float64)
    if z1.ndim != 2 or z1.shape != z2.shape:
        raise ValueError("z1 and z2 must be 2-D arrays of the same shape")
    n_paths, n_steps = z1.shape
    out = np.empty((n_paths, n_steps + 1))
    _lib.cq_ss_log_paths(z1, z2, n_paths, n_steps, chi0, xi0, phi, m_chi, m_xi, l11, l21, l22, out)
    return out
