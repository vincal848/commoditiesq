# CommoditiesQ architecture

CommoditiesQ is a Python library for quantitative energy-commodity work,
with a C++ core for heavy numerics and a planned kdb+/q interface. It covers
five areas:

- **Markets:** crude oil, refined products, natural gas and power, with
  coal and carbon to follow.
- **Weather** as a first-class input.
- **A data layer** that puts one interface over many independent vendors.
- **Stochastic models** for spot prices and futures curves.
- **Pricing** of derivatives and physical assets.

## Decisions

| Area | Choice | Modeled on |
|---|---|---|
| Native core | C++17 exposed with nanobind, built by scikit-build-core + CMake, abi3 wheels via cibuildwheel | Polars, SciPy, QuantLib |
| Tabular data | Polars / Arrow at the data boundary (`.to_pandas()` always available) | Polars, pyarrow |
| Numerical APIs | NumPy arrays and small typed objects | SciPy, scikit-learn |
| Vendor access | One fetcher per (dataset, vendor) behind a registry | OpenBB Platform |
| Storage | Per-user download cache, finalized data only, no database | `scipy.datasets`, `sklearn.datasets` |
| Pricing | Immutable instruments priced by swappable engines | QuantLib, without Observer/Handle |
| Model fitting | `fit()` returns a result object, models are immutable | statsmodels, arch |
| kdb+/q | Arrow ↔ q via PyKX | PyKX |

## Layers

Dependencies form a DAG and point only downward. CI enforces this with
`import-linter` contracts.

```
                         pricing
                     (instruments, engines)
                            │
              ┌─────────────┴─────────────┐
           models                    fundamentals
   (spot, curve, calibration)   (inventories, demand, stack)
              │                 │         │
              └──────┬──────────┘         │
                   curves              weather
              (ForwardCurve)    (regions, degree days)
                     │                    │
                     └────────┬───────────┘
                            data
               (datasets, fetchers, registry, cache)
                              │
                         instruments
              (commodities, contracts, calendars)
                              │
                            core
             (schemas, units, time, errors, config)

  commoditiesq._core (C++/nanobind): RNG, SDE engines, Kalman,
  LSMC, merit-order clearing. Called by models, fundamentals and pricing.
```

## Package layout

```
src/commoditiesq/
  core/          schemas.py, units.py, timeutil.py, errors.py, config.py
  instruments/   commodity.py, contract.py, calendars.py,
                 products.py (CL, BZ, NG, HO, RB), power.py (NERC holidays, blocks, ISOs)
  data/          datasets.py, fetcher.py, registry.py, http.py, cache.py,
                 fetchers/{eia,noaa,herbie,open_meteo,cftc,fred,gridstatus,
                           cme,ice,entsoe,gie,bloomberg,lseg,ibkr,platts,argus,kdb,...}/
  weather/       degree_days.py (incl. Region), normals.py, forecast.py
  curves/        forward_curve.py, construction.py, interpolation.py,
                 shaping.py, seasonality.py, rolling.py
  fundamentals/  inventories.py, storage.py, convenience_yield.py,
                 demand.py, supply_stack.py, balances.py
  models/        base.py, results.py,
                 spot/{gbm,schwartz1f,schwartz_smith,gibson_schwartz,mrjd,
                       lucia_schwartz,regime_switching}.py,
                 curve/{clewlow_strickland,pca}.py,
                 calibration/{kalman,mle,historical}.py
  pricing/       products.py, market.py, greeks.py,
                 engines/{black76,margrabe,kirk,turnbull_wakeman,monte_carlo,lsmc}.py
  risk/          scenarios.py, var.py
  interop/       kdb.py
cpp/
  include/cq/    rng.hpp, sde.hpp, kalman.hpp, lsmc.hpp, stack.hpp
  src/           *.cpp
  bindings/      module.cpp  ->  commoditiesq._core
q/               native q analytics (M7)
tests/           unit tests, reference/ (NumPy oracles for C++), fixtures/ (recorded vendor responses)
benchmarks/
docs/
```

## Components

### core

- `schemas.py` holds the canonical Arrow schemas for every dataset. Every row
  carries `source`, `unit` and `currency`, plus **`available_utc`**: the time
  the value became known. Backtests filter on that column, so they can't use
  data from the future.
- `units.py` handles conversions between bbl, MMBtu, MWh, therm and metric
  tonnes, plus heat rates. Energy conversions need a commodity-specific heat
  content, which pint doesn't model, so the module keeps a small
  heat-content table.
- `config.py` reads API keys from constructor arguments or from
  `CQ_<VENDOR>_API_KEY`. Keys are never logged or put in URLs.

### instruments

- `Commodity`: a frozen dataclass with name, family, default unit and
  currency.
- `ContractSpec`: exchange, symbol root, size, unit, tick, listing cycle,
  expiry rule and delivery type.
- `Contract`: a spec plus a delivery period, with `expiry`,
  `delivery_start` and `delivery_end`.
- `TradingCalendar`: holidays come from `exchange_calendars` / `holidays`.
  **Expiry rules are written here** (CL, BZ, NG, HO, RB, power), because
  no library covers them.
- Power: `PowerHub` (ISO plus zone or node) and `Block` (peak, off-peak,
  7x24, 2x16, 7x8, per each ISO's definition).

### data

Vendor access follows the OpenBB Platform fetcher pattern.

- **Datasets** pair a query type (`data/datasets.py`: `SpotQuery`,
  `WeatherObsQuery`, `WeatherForecastQuery`, `CotQuery`, ...) with an output
  schema (`core/schemas.py`). Live today: `spot_prices` (fred),
  `weather_obs` (noaa), `weather_forecast` (open_meteo), `cot_positions`
  (cftc), `inventories` and `futures_settlements` (eia), `power_lmp`
  (gridstatus).
- **`Fetcher[Query]`**: one per (dataset, vendor), with two steps kept apart
  so vendor parsing can be tested offline:
  1. `extract(query)` does the network calls only and returns raw payloads.
  2. `transform(raw, query)` is pure: payloads in, canonical frame out.
     It's tested against recorded responses in `tests/fixtures/`.
- **Registry** keyed by (dataset, vendor):
  - `cq.get("spot_prices", "fred", start=..., end=..., locations=[...])` fetches data.
    `vendor` can be left out when one vendor serves the dataset.
  - `cq.vendors("weather_obs")` lists the vendors that serve a dataset.
- **Adapt before writing.** Where a maintained library exists, the fetcher
  wraps it behind an optional extra. Examples: gridstatus for the US ISOs,
  entsoe-py for European power, herbie for HRRR/GFS/ECMWF, blpapi/xbbg for
  Bloomberg. Custom code is only for gaps such as EIA v2, CFTC, GIE and
  CME settlements.
- **Extras:** `commoditiesq[iso]` (gridstatus) today; `[europe]`,
  `[bloomberg]`, `[lseg]`, `[ibkr]`, `[kdb]` as those vendors land. The base
  install has no vendor SDKs.
- `http.py` is a standard-library GET with retry and exponential backoff.

#### Storage (SciPy / scikit-learn model)

| | |
|---|---|
| Location | `get_data_home()`: `COMMODITIESQ_DATA` if set, otherwise the OS user cache directory (`platformdirs`) |
| API | `cq.get(..., data_home=None, cache=True)`, `cq.clear_data_home(vendor=None)` |
| Format | The canonical frame as Parquet at `<data_home>/<vendor>/<dataset>/<query-hash>.parquet`, written to a `.part` file and renamed into place |
| What's cached | Only **final** data, decided per dataset by `is_final(query, now)`: past settlements, past observations, archived forecasts. Queries that touch the current period always re-fetch |
| Not included | Databases or warehouses. DuckDB and kdb+ remain the user's choice |

### weather

- Weather datasets (`weather_obs`, `weather_forecast`) come through `data`.
  This layer adds the analytics on top, working on those frames.
- `daily_degree_days(obs, tz, base_f=65)` gives HDD and CDD per local day
  using the NOAA (max + min) / 2 convention, and drops incomplete days.
- `Region(name, weights)` is a weighted station set (population-weighted for
  gas demand, load-weighted for power). `.degree_days()` renormalizes over
  the stations present and drops days below a coverage threshold.
- `normals(daily, last_year, years)` gives 10-, 15- or 30-year normals by
  calendar day, with 29 Feb folded into 28 Feb. `vs_normal()` adds anomalies.
- `ensemble_summary()` gives ensemble mean, spread and percentiles per run.
  `revisions()` gives the change against the prior run for the same valid
  time, which is what weather-driven markets trade on.

### curves

- `ForwardCurve` is immutable (read-only NumPy arrays) and holds
  non-overlapping delivery periods with prices. Built with:
  - `ForwardCurve.from_contracts(asof, contracts, prices, unit)`.
  - `ForwardCurve.from_settlements(frame, root, trade_date)`, from a
    validated `futures_settlements` frame.
- Its methods:
  - `.at(dates, method)`: `flat` preserves contract prices, `linear`
    interpolates between period midpoints. A seasonal max-smoothness spline
    comes later.
  - `.to_hourly(tz, block, profile)` shapes each period's price into hourly
    prices with a weekday × hour profile, preserving each period's average.
    Peak and off-peak curves shape separately through `block`.
  - `.to_polars()`.
- Planned later: `.spread(other)`, `.roll()` and `.to_arrow()`, added when
  something uses them.

### models

- **`StochasticModel`** (spot-factor models) has:
  - `simulate(t_grid, n_paths, seed, measure="Q") -> Paths`
  - `forward(state, T)`
  - `log_likelihood(data)`
  - `fit(data, method=...) -> FitResult`
- **`ForwardCurveModel`** (whole-curve, HJM-style models) has:
  - `evolve(curve, t_grid, n_paths) -> CurveScenarios`
  - `fit(...)`
- **`FitResult`** follows statsmodels: params, standard errors,
  log-likelihood, AIC/BIC, diagnostics, and `.model` (a new calibrated
  model). Models are never mutated in place.

| Model | Factors | Use |
|---|---|---|
| GBM / Black-76 | 1 | baseline |
| Schwartz (1997) one-factor | 1 | mean-reverting oil and gas |
| Schwartz–Smith (2000) | 2 | short-term deviation plus long-term level, oil and gas curves |
| Gibson–Schwartz (1990) | 2–3 | stochastic convenience yield, storables |
| Mean-reverting jump diffusion | 1 + jumps | power price spikes |
| Lucia–Schwartz (2002) | 1–2 + seasonality | power, gas |
| Regime-switching | 1 per regime | power, crisis regimes |
| Clewlow–Strickland multi-factor | n | whole-curve dynamics |
| PCA curve model | n | empirical curve risk |

Calibration methods are Kalman-filter maximum likelihood on futures panels
(the likelihood loop runs in C++), historical MLE, and moment matching.

### fundamentals

- `InventoryAnalyzer` covers EIA crude, gasoline and distillate stocks and
  weekly gas storage. It computes deviation from the 5-year range and the
  surprise against consensus.
- `implied_convenience_yield(curve, rates, storage_cost)` backs the
  convenience yield out of a curve.
- `DemandModel` maps weather to load or gas burn.
- `SupplyStack` builds a merit order from units (capacity, heat rate, fuel,
  variable O&M, emissions rate). `clear(load, fuel_prices)` returns the price
  and the marginal unit; the clearing loop runs in C++.
- `Balance` is a supply/demand balance sheet for each commodity.

### pricing

QuantLib's instrument/engine split, made immutable. You call
`engine.price(product, market)`, so the same product can be priced several
ways.

- **Products:** `Future`, `EuropeanOption`, `SpreadOption` (crack, spark,
  dark), `AveragePriceOption`, `StorageContract`, `SwingContract`,
  `TollingAgreement`.
- **Engines:** `Black76`, `Margrabe`, `Kirk`, `TurnbullWakeman`,
  `MonteCarlo(model)`, `LSMC(model)`.
- `greeks.py` covers analytic Greeks where they exist and bump-and-reprice
  otherwise.

### _core (C++ / nanobind)

- A counter-based **Philox** RNG gives reproducible, parallel random streams.
- SDE engines with exact or Euler stepping, using OpenMP across paths.
- Kalman likelihood, the LSMC regression, and merit-order clearing.
- **Rule:** every kernel has a NumPy reference in `tests/reference/`, and the
  tests require the two to agree on identical random draws. The public API
  has a single path.

### kdb+/q (M7)

- Arrow everywhere means PyKX converts in both directions with zero copies.
- `interop/kdb.py` provides `to_q` and `from_q`, and `fetchers/kdb` reads
  from a user's tickerplant or historical database like any other vendor.
- `q/` holds native q versions of curve building and Black-76 for desks that
  run q.

## Design checks against major libraries

| Rule | Compared with | Result |
|---|---|---|
| Downward dependency DAG | QuantLib, scikit-learn | Kept, and enforced with import-linter |
| Vendor access | OpenBB (per-dataset fetchers), pandas-datareader (per-source readers, which broke as APIs changed) | Per-dataset fetchers instead of one class per vendor |
| Writing every wrapper ourselves | gridstatus, entsoe-py, herbie, xbbg | Adapt existing libraries; write only the gaps |
| Return types | Polars/pyarrow for data, SciPy/scikit-learn for numerics | Frames at the data boundary, arrays inside |
| Pricing | QuantLib, FinancePy, rateslib | Instrument/engine split, immutable |
| Fitting | statsmodels, arch | `fit()` returns a result object |
| Native core | Polars, SciPy, QuantLib | nanobind with abi3 wheels |
| Reference implementations | SciPy, scikit-learn (one runtime path) | NumPy versions only as test oracles |
| Storage | scipy.datasets, sklearn.datasets | Per-user download cache, finalized data only |
| Units | pint | Own module, because energy conversions depend on the commodity |
| Calendars | exchange_calendars, pandas_market_calendars | Library holidays, our own expiry rules |
