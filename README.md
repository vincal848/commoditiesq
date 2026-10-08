# CommoditiesQ

Quantitative energy-commodity modeling for Python, with a C++ core.

- **Markets:** crude oil, refined products, natural gas and power, with coal
  and carbon to follow.
- **Weather:** observations, forecasts, degree days and demand-weighted
  regions.
- **Data:** one API over many vendors (EIA, NOAA, the ISOs, CME, ICE,
  ENTSO-E, Bloomberg and more), returning Polars/Arrow frames with
  point-in-time timestamps.
- **Stochastic curves:** Schwartz, Schwartz–Smith, Gibson–Schwartz,
  jump-diffusion, Lucia–Schwartz, regime-switching, Clewlow–Strickland and
  PCA models, with Kalman-filter calibration.
- **Fundamentals:** inventories, convenience yield, weather-driven demand
  and power merit-order stacks.
- **Pricing:** Black-76, spread options, average-price options, and storage,
  swing and tolling valuation by LSMC.
- **kdb+/q** integration through PyKX (planned).

> **Status: M0 (foundations).** Build system, CI and canonical schemas are in place; no models or data yet. The design is in
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the milestones and
> vendor targets are in [docs/ROADMAP.md](docs/ROADMAP.md).

## Intended usage

```python
import commoditiesq as cq

# Data: one call, any vendor that serves the dataset
settles = cq.get("futures_settlements", vendor="cme", root="NG",
                 start="2024-01-01", end="2026-09-30")

# Curves
curve = cq.curves.CurveBuilder.from_settlements(settles.filter(asof="2026-09-30"))

# Models: fit returns a result object; models are immutable
fit = cq.models.SchwartzSmith().fit(settles, method="kalman")
paths = fit.model.simulate(t_grid, n_paths=100_000, seed=42)

# Pricing: instruments priced by engines
spark = cq.pricing.SpreadOption(long=power_hub, short=gas_hub, heat_rate=7.5, ...)
cq.pricing.engines.Kirk().price(spark, market)
```

## Development

Needs Python 3.12+ and a C++17 compiler: MSVC Build Tools on Windows, gcc or
clang elsewhere. CMake and nanobind are fetched automatically during the build.

```bash
pip install -e ".[dev]"
```

```bash
pytest && ruff check . && mypy && lint-imports
```

`lint-imports` enforces the layer rules in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
CI builds one stable-ABI wheel per platform (Linux and Windows; macOS paused) and runs
the tests against it.
