# CommoditiesQ

Quantitative commodity models for Python, with the hot loops in C.

Covers the main energy markets (crude, natural gas and power): stochastic
spot and forward-curve models, supply and demand (merit-order) price
formation, and the derivatives and physical assets priced off them.

> Private while M1 to M3 come together. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Quickstart

```python
import numpy as np
from commoditiesq import SchwartzSmith

m = SchwartzSmith(kappa=1.5, sigma_chi=0.30, sigma_xi=0.15, rho=0.3,
                  mu_xi=0.02, lam_chi=0.05, lam_xi=0.01)
chi0, xi0 = 0.05, np.log(72.0)

curve = m.forward(chi0, xi0, T=np.arange(1, 25) / 12)      # 24-month strip
paths = m.simulate(chi0, xi0, T=2.0, n_steps=504, n_paths=50_000,
                   rng=42, engine="c")                       # risk-neutral spot paths
```

## Build

The C kernels build into a shared library inside the package.

| OS | Compiler | Command |
|---|---|---|
| Linux / WSL | gcc | `make test` |
| macOS | clang (Xcode CLT, `gcc` alias) | `make test` |
| Windows | [WinLibs GCC](https://winlibs.com) (`winget install BrechtSanders.WinLibs.POSIX.UCRT`) | `mingw32-make test` |

Then `pip install -e .` to import it from anywhere.

## Roadmap

| | Milestone | Status |
|---|---|---|
| M1 | Spot models: Schwartz-Smith two-factor (done); Schwartz one-factor, mean-reverting jump diffusion for power, seasonality | in progress |
| M2 | Futures-curve calibration: Kalman-filter maximum likelihood on CL / NG strips | |
| M3 | Supply and demand: merit-order stack cleared against stochastic load (NYISO) | |
| M4 | Derivatives: Black-76, Kirk spread options (crack, spark), calendar spreads | |
| M5 | Gas storage valuation by least-squares Monte Carlo | |

## Layout

```
commoditiesq/   Python API; every model has a NumPy reference implementation
src/            C kernels (cq.h / cq.c), loaded through commoditiesq/_native.py
tests/          plain-assert checks, runnable directly or under pytest
```
