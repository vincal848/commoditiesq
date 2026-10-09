"""LSMC storage valuation and monthly deltas: one kernel call, and deltas serial vs threaded.

Run: python benchmarks/lsmc_speed.py   (from the repo root, package installed)
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
import test_lsmc as fixtures

from commoditiesq.pricing.engines import LSMC

engine = LSMC(kappa=5.0, sigma=0.5, n_paths=10_000, levels=26, seed=1)
problem = engine._problem(fixtures.STORAGE, fixtures.MARKET)
paths = engine._spot_paths(problem, np.random.default_rng(1))

t0 = time.perf_counter()
engine._solve(problem, paths)
print(f"one valuation (365 days x 26 levels x 10k paths): {time.perf_counter() - t0:.2f}s")
for workers in (1, os.cpu_count()):
    t0 = time.perf_counter()
    engine.deltas(fixtures.STORAGE, fixtures.MARKET, workers=workers)
    print(f"monthly deltas (24 revaluations), {workers} thread(s): {time.perf_counter() - t0:.1f}s")
