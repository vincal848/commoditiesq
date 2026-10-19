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
- **Pricing:** Black-76, spread options, average-price options, SVI vol surfaces,
  and storage (with ratchets and fuel), swing and tolling valuation by LSMC.
- **Risk and backtests:** VaR and ES, tenor deltas and stress scenarios; a point-in-time
  backtester and a futures backtester with rolls, costs and margin.
- **kdb+/q** interop through PyKX: every dataset round-trips to q tables.

> **Status: v0.1.0, private.** Roadmap M0–M7, follow-ups N1–N13, gap work P1–P6 and
> additions A1–A8 are done; what waits on licenses or API keys is listed in
> [docs/ROADMAP.md](docs/ROADMAP.md). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
> Changes: [CHANGELOG.md](CHANGELOG.md).

## Usage

```python
from datetime import date

import commoditiesq as cq
from commoditiesq.models import FuturesPanel, SchwartzSmith
from commoditiesq.pricing import Market, SpreadOption
from commoditiesq.pricing.engines import Kirk

# Data: one call, any vendor that serves the dataset; every row has available_utc
settles = cq.get(
    "futures_settlements", "eia", start="2015-01-01", end="2024-04-05", roots=["CL"], contracts=4
)
spot = cq.get("spot_prices", "fred", start="2025-01-01", end="2026-09-30", locations=["Henry Hub"])

# Curves and models: fit returns a result object; models are immutable
curve = cq.curves.ForwardCurve.from_settlements(settles, "CL", date(2024, 4, 5))
fit = SchwartzSmith.fit(FuturesPanel.from_settlements(settles, "CL"))
print(fit.params, fit.aic)

# Pricing: products priced by engines
market = Market(
    asof=date(2026, 1, 2),
    rate=0.04,
    forwards={"PJM": 60.0, "HH": 3.5},
    vols={"PJM": 0.5, "HH": 0.4},
    correlations={("PJM", "HH"): 0.6},
)
spark = SpreadOption("PJM", "HH", ratio=7.5, strike=5.0, expiry=date(2026, 7, 1))
print(Kirk().price(spark, market))
```

More in [`examples/`](examples) (gas storage valuation and hedging, weekly
storage estimates, a point-in-time backtest, a NYISO merit order) and the docs
site: `pip install -e ".[docs]" && mkdocs serve`.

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
CI builds one stable-ABI wheel per platform (Linux and Windows; macOS on a manual
run with the `macos` input) and runs the tests against it.
