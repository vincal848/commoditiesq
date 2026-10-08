"""C++ Kalman filter vs the pure-Python oracle on a calibration-sized problem.

Run: python benchmarks/kalman_speed.py   (from the repo root, package installed)
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
from reference.kalman import kalman_filter as python_filter

from commoditiesq.models.calibration import kalman_filter

T, m, k = 2400, 4, 2  # ~10 years of daily data, 4 contracts, 2 factors
rng = np.random.default_rng(0)
A = np.tile(np.diag([0.99, 1.0]), (T, 1, 1))
Q = np.tile(np.diag([1e-4, 4e-5]), (T, 1, 1))
args = {
    "y": rng.standard_normal((T, m)),
    "Z": rng.standard_normal((T, m, k)),
    "d": np.zeros((T, m)),
    "A": A,
    "c": np.zeros((T, k)),
    "Q": Q,
    "h": np.full(m, 1e-4),
    "x0": np.zeros(k),
    "P0": np.eye(k),
}


def best(f, n):  # type: ignore[no-untyped-def]
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        f(**args)
        times.append(time.perf_counter() - t0)
    return min(times)


cpp, py = best(kalman_filter, 50), best(python_filter, 3)
print(f"C++ {cpp * 1e3:.2f} ms   Python {py * 1e3:.1f} ms   speedup {py / cpp:.0f}x")
