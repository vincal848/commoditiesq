"""Calibrate Schwartz-Smith to WTI futures and compare it with a random walk.

Data: EIA's keyless NYMEX contract 1-4 settlements (cq.get, cached after the
first run). Run: python examples/calibrate_crude.py
"""

import math

import numpy as np

import commoditiesq as cq
from commoditiesq.models import GBM, FuturesPanel, SchwartzSmith

settles = cq.get(
    "futures_settlements", "eia", start="2015-01-01", end="2024-04-05", roots=["CL"], contracts=4
)
panel = FuturesPanel.from_settlements(settles, "CL")
print(f"panel: {panel.log_price.shape[0]} trading days x {panel.log_price.shape[1]} contracts")

ss = SchwartzSmith.fit(panel)
rw = GBM.fit(panel)
print(f"AIC  Schwartz-Smith {ss.aic:,.0f}   random walk {rw.aic:,.0f}")
for name in ("kappa", "sigma_chi", "sigma_xi", "rho"):
    print(f"  {name:10s} {ss.params[name]:7.3f} +- {ss.stderr[name]:.3f}")
print(f"short-term half-life: {365 * math.log(2) / ss.params['kappa']:.0f} days")

# The fitted model's forward curve from the last filtered state.
x_last = ss.filtered[-1]
tenors = np.array([1, 3, 6, 12, 24]) / 12
for months, price in zip([1, 3, 6, 12, 24], ss.model.forward(x_last, tenors), strict=True):
    print(f"  {months:2d}-month forward: {price:6.2f} $/bbl")
