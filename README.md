# CommoditiesQ

Quantitative commodity modeling for Python, with a C++ core.

- **Markets:** crude oil, refined products, natural gas, power, coal and carbon;
  metals (COMEX, LME) and agriculture (CBOT grains, ICE softs); books in several
  currencies, valued in US dollars with FRED FX rates.
- **Weather:** observations, forecasts, degree days and demand-weighted
  regions; HDD, CDD and CAT futures and options by burn analysis or a temperature model.
- **Data:** one API over many vendors (EIA, NOAA, the ISOs, CME, ICE,
  ENTSO-E, Bloomberg and more), returning Polars/Arrow frames with
  point-in-time timestamps.
- **Stochastic curves:** Schwartz, Schwartz–Smith, Gibson–Schwartz,
  jump-diffusion, Lucia–Schwartz, regime-switching, Clewlow–Strickland and
  PCA models, with Kalman-filter calibration.
- **Fundamentals:** inventories, convenience yield, weather-driven demand
  and power merit-order stacks.
- **Pricing:** Black-76, American options, spread and calendar spread options, average-price
  options, options on swaps, SVI vol surfaces, Heston and Dupire local vol, Samuelson and
  seasonal term-structure vol, real options on operating assets,
  and storage (with ratchets and fuel), swing and tolling valuation by LSMC.
- **Risk and backtests:** VaR and ES, tenor deltas and stress scenarios; a point-in-time
  backtester and a futures backtester with rolls, costs and margin.
- **Hedging:** minimum-variance and cross hedges, rolling ratios judged out of sample, strip
  and stack hedges, roll timing.
- **Power valuation:** battery storage dispatch, FTR/CRR burn, renewable capture prices,
  capacity revenue.
- **Freight and LNG:** FFAs on Baltic indices, voyage economics, freight-adjusted arbitrage,
  LNG netbacks and the US cargo cancellation option.
- **Credit:** commodity swaps, simulated counterparty exposure with collateral (EE, PFE,
  effective EPE) and CVA.
- **Desk:** a trade blotter with daily MTM, risk limits, historical stress windows and a
  SPAN-style initial margin estimate.
- **kdb+/q** interop through PyKX: every dataset round-trips to q tables.

> **Status: v0.1.0, private.** Roadmap M0–M7, follow-ups N1–N13, gap work P1–P6 and
> additions A1–A26 are done; what waits on licenses or API keys is listed in
> [docs/ROADMAP.md](docs/ROADMAP.md). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
> Changes: [CHANGELOG.md](CHANGELOG.md). Your own data (Bloomberg, Refinitiv, DataMine, files,
> databases): [docs/custom_data.md](docs/custom_data.md). API policy: [docs/stability.md](docs/stability.md).

## Usage

```python
from datetime import date

import commoditiesq as cq
from commoditiesq.pricing import EuropeanOption, SpreadOption

asof = date(2024, 4, 5)
market = cq.market(["CL", "NG"], asof)  # forwards, curves, realised vols, correlations, rate

cq.price(EuropeanOption("CLM24", 90.0, date(2024, 5, 15), "call"), market)  # Black-76
cq.price(SpreadOption("CL", "NG", ratio=10.0, strike=50.0, expiry=date(2024, 6, 1)), market)  # Kirk
cq.curve("CL", asof)  # the forward curve on its own
```

[docs/quickstart.md](docs/quickstart.md) says what `cq.market` fills in and from where, and
[docs/tutorials/](docs/tutorials) walks through spreads, storage, stress tests, backtests and
curve models. The full API is underneath:

```python
from commoditiesq.models import FuturesPanel, SchwartzSmith

settles = cq.get(
    "futures_settlements", "eia", start="2015-01-01", end="2024-04-05", roots=["CL"], contracts=4
)
fit = SchwartzSmith.fit(FuturesPanel.from_settlements(settles, "CL"))  # result object, immutable model
print(fit.params, fit.aic)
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
