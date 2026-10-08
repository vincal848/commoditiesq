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

> **Status: M3 done.** Contract specs and calendars, power blocks, `ForwardCurve`, the `cq.get` data layer (FRED, NOAA, Open-Meteo, CFTC, EIA, ISO prices via gridstatus) and weather analytics are in place. Stochastic models with Kalman calibration (GBM, Schwartz 1F, Schwartz–Smith, Lucia–Schwartz, MRJD) are in. Pricing (M4) is next. The design is in
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the milestones and
> vendor targets are in [docs/ROADMAP.md](docs/ROADMAP.md).

## Intended usage

```python
from datetime import date

import commoditiesq as cq

# Data: one call, any vendor that serves the dataset (works today)
spot = cq.get("spot_prices", "fred", start="2025-01-01", end="2026-09-30",
              locations=["Henry Hub", "WTI Cushing"])
obs = cq.get("weather_obs", "noaa", start="2025-12-01", end="2026-02-28",
             stations=["USW00094728"])                      # Central Park
hdd = cq.weather.daily_degree_days(obs, tz="America/New_York")

# Planned: futures settlements arrive with the CME fetcher (M4)
settles = cq.get("futures_settlements", vendor="cme", root="NG",
                 start="2024-01-01", end="2026-09-30")

# Curves
curve = cq.curves.ForwardCurve.from_settlements(settles, root="NG", trade_date=date(2026, 9, 30))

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
