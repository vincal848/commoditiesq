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
- **kdb+/q** interop through PyKX: every dataset round-trips to q tables.

> **Status: roadmap M0–M7 complete** (items needing licenses or API keys are listed in [docs/ROADMAP.md](docs/ROADMAP.md)). Contract specs and calendars, power blocks, `ForwardCurve`, the `cq.get` data layer (FRED, NOAA, Open-Meteo, CFTC, EIA, ISO prices via gridstatus) and weather analytics are in place. Stochastic models with Kalman calibration (GBM, Schwartz 1F, Schwartz–Smith, Lucia–Schwartz, MRJD) are in. Pricing (Black-76, Margrabe, Kirk, Turnbull–Wakeman APOs, Monte Carlo) is in. Fundamentals (storage vs 5-year range, convenience yield, weather-driven demand, merit-order stack) are in. Gibson–Schwartz, regime switching, PCA and Clewlow–Strickland curve models, and LSMC storage, swing and tolling valuation are in. kdb+/q interop through PyKX is in. The design is in
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the milestones and
> vendor targets are in [docs/ROADMAP.md](docs/ROADMAP.md).

## Intended usage

```python
from datetime import date

import commoditiesq as cq

# Data: one call, any vendor that serves the dataset (works today)
spot = cq.get(
    "spot_prices", "fred", start="2025-01-01", end="2026-09-30", locations=["Henry Hub", "WTI Cushing"]
)
obs = cq.get(
    "weather_obs", "noaa", start="2025-12-01", end="2026-02-28", stations=["USW00094728"]
)  # Central Park
hdd = cq.weather.daily_degree_days(obs, tz="America/New_York")

# Planned: futures settlements arrive with the CME fetcher (M4)
settles = cq.get("futures_settlements", vendor="cme", root="NG", start="2024-01-01", end="2026-09-30")

# Curves
curve = cq.curves.ForwardCurve.from_settlements(settles, root="NG", trade_date=date(2026, 9, 30))

# Models: fit returns a result object; models are immutable
fit = cq.models.SchwartzSmith().fit(settles, method="kalman")
paths = fit.model.simulate(t_grid, n_paths=100_000, seed=42)

# Pricing: products priced by engines
market = cq.pricing.Market(
    asof=date(2026, 1, 2),
    rate=0.04,
    forwards={"PJM": 60.0, "HH": 3.5},
    vols={"PJM": 0.5, "HH": 0.4},
    correlations={("PJM", "HH"): 0.6},
)
spark = cq.pricing.SpreadOption("PJM", "HH", ratio=7.5, strike=5.0, expiry=date(2026, 7, 1))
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
