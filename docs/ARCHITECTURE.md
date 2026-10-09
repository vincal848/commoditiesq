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
          backtest  |  risk  |  interop (kdb)
     (point-in-time)   (VaR, ES)   (PyKX)
                            │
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

  commoditiesq._core (C++/nanobind): Kalman filter, Hamilton filter, LSMC backward induction. Called by models, fundamentals and pricing.
```

## Package layout

```
src/commoditiesq/
  core/          schemas.py, units.py (conversions, heat rates, crack/spark/dark spreads), errors.py
  evaluation.py  forecast scores (MAE, MASE, pinball, CRPS), Diebold-Mariano, Mincer-Zarnowitz,
                 interval coverage / Kupiec, walk-forward splits (a sibling of core)
  instruments/   contract.py, calendars.py (CME, ICE Europe, UK business days),
                 products.py (CL, BZ, NG, HO, RB; coal ATW, NCF; TTF, NBP, EUA, German power),
                 power.py (NERC holidays, blocks, 7 ISOs, EU bidding zones), carbon.py (RGGI
                 reserve price and CCR/ECR triggers)
  data/          api.py (cq.get), datasets.py, fetcher.py, http.py, cache.py,
                 fetchers/{eia,eia860,eia923,noaa,noaa_cpc,open_meteo,cftc,fred,gridstatus,rggi,
                           carb,energy_charts}.py
                 (licensed vendors wait on credentials: see ROADMAP)
  weather/       degree_days.py (incl. Region), normals.py, forecast.py
  curves/        forward_curve.py (interpolation, shaping, spreads, roll, Arrow),
                 smooth.py (maximum-smoothness daily curve), rolling.py (continuous futures)
  fundamentals/  storage.py, storage_model.py (weekly storage from degree days),
                 balance.py (petroleum balance sheet, stock-change estimate), fuels.py (delivered
                 fuel costs), fleet.py (supply-stack fleet from EIA-860/923),
                 convenience_yield.py, demand.py, supply_stack.py (incl. calibrate_stack)
  models/        base.py (GaussianModel, Paths), gaussian.py (GBM, Schwartz1F, SchwartzSmith,
                 LuciaSchwartz, GibsonSchwartz), mrjd.py, regime.py, curve.py (PCA,
                 ClewlowStrickland), panel.py (FuturesPanel), fitting.py (MLE, FitResult),
                 carbon.py (floored allowance price model),
                 calibration/{kalman,hamilton,lsmc}.py (C++ entry points)
  pricing/       products.py, market.py, greeks.py,
                 engines/{base,black (Black76),spread (Margrabe, Kirk),asian (Turnbull-Wakeman),
                          monte_carlo,lsmc (storage, swing, tolling; plans, hedges, deltas)}.py
  risk/          var.py (historical, Monte Carlo, delta-normal VaR/ES; Kupiec)
  backtest/      engine.py (PointInTime views, run, BacktestResult)
  interop/       kdb.py
cpp/
  include/cq/    kalman.hpp, hamilton.hpp, lsmc.hpp
  src/           *.cpp
  bindings/      module.cpp  ->  commoditiesq._core
q/               native q analytics (M7)
examples/        runnable scripts on live data (output recorded in docs/examples/)
tests/           unit tests, reference/ (Python oracles for C++), fixtures/ (recorded vendor responses)
benchmarks/
docs/            mkdocs site (mkdocs build --strict)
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
  (cftc), `inventories` and `futures_settlements` (eia), `power_lmp` and
  `load` (gridstatus).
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

- **`GaussianModel`** (`models/base.py`) is the base for every linear
  Gaussian factor model. A model is a frozen dataclass of parameters that
  only defines `moments(tau, measure)`, the exact conditional mean and
  covariance of its factors. Everything else is shared:
  - `simulate(x0, times, n_paths, seed, measure) -> Paths`, exact on any grid;
  - `log_forward(x0, T)` / `forward(x0, T)` from the Q moments;
  - `fit(panel, start=None, fixed=None) -> FitResult`, Kalman maximum
    likelihood (Schwartz & Smith 2000). The measurement equation is
    ln F = season + h' (M x + m^Q) + 1/2 h' V^Q h, affine in the factors, and
    the transition is the P moments over each gap between dates.
- **`MRJD`** (`models/mrjd.py`) is the non-Gaussian exception. It simulates
  jumps exactly (each decays from its own arrival time) and fits spot series
  by mixture-density maximum likelihood.
- **`FuturesPanel`** (`models/panel.py`) holds dated log futures prices with
  each contract's time to expiry. It's built from a `futures_settlements`
  frame (`from_settlements`) or a spot series (`from_spot`, tau = 0).
- **`FitResult`** follows statsmodels: params, delta-method standard
  errors, log-likelihood, AIC/BIC, filtered factors, fitted log prices, and
  `.model` (a new calibrated model). Models are never mutated in place.
  `fixed=` holds parameters constant, e.g. risk premia when fitting spot data.
- **`RegimeSwitching`** (`models/regime.py`) is a two-regime Markov-switching
  AR(1) for spiky prices, fitted with the Hamilton filter (in C++). Regime 0
  is always the calm one.
- **Whole-curve models** (`models/curve.py`):
  - `contract_returns()` gives same-contract daily returns by position, so a
    roll is never counted as a price move.
  - `pca()` gives principal components of the curve's returns.
  - `ClewlowStrickland`: dF/F = sum_k sigma_k(T - t) dW_k. It's built
    directly or `from_pca`, and `evolve(curve, times, n_paths)` simulates
    whole curves, each forward an exact martingale.

| Model | Factors | Use |
|---|---|---|
| `GBM` | 1 | random-walk benchmark |
| `Schwartz1F` (Schwartz 1997) | 1 | mean-reverting oil and gas |
| `SchwartzSmith` (2000) | 2 | short-term deviation plus long-term level, oil and gas curves |
| `GibsonSchwartz` (1990; Schwartz 1997 model 2) | 2 | stochastic convenience yield, storables |
| `MRJD` | 1 + jumps | power price spikes |
| `LuciaSchwartz` (2002) | 2 + seasonality | power, gas |
| `RegimeSwitching` | 2 regimes | power spikes, crisis regimes |
| `ClewlowStrickland` | n | whole-curve dynamics |
| `pca` | n | empirical curve risk |

Calibration is Kalman-filter maximum likelihood on futures panels (or on a
spot series as a one-column panel), with the filter in C++. On EIA NYMEX
contracts 1-4 over 2015-2024:

- **CL:** Schwartz-Smith beats Schwartz 1F and the random walk by AIC, and
  short-term shocks have a 62-day half-life.
- **NG:** Lucia-Schwartz's annual cycle beats plain Schwartz-Smith, with
  the peak in mid-January.
- **CL, Gibson-Schwartz:** reaches the same maximized log-likelihood as
  Schwartz-Smith (29,820.5 vs 29,819.1), as their proven equivalence
  requires.
- **CL, PCA:** a parallel level move explains 97.9% of curve variance, with
  loadings falling with maturity (the Samuelson effect).

### fundamentals

- `five_year_stats(inventories)` compares each week with the same ISO week of
  each of the previous 5 years, as EIA does: average, range, and deviation
  in units and percent. `weekly_change()` gives net injections and
  withdrawals. Real data shows the spring-2024 gas storage surplus at +39%.
- `implied_convenience_yield(curve, spot, rate, storage_cost)` inverts cost
  of carry. `spread_convenience_yield(curve, rate)` does the same between
  consecutive contracts and needs no spot price. On EIA NG data, the theory
  of storage holds: a storage surplus goes with a wider deseasonalized front
  spread (t > 3).
- `DemandModel.fit(days)` regresses daily load on HDD, CDD, weekday and
  NERC-holiday effects. It explains NYISO 2023-24 daily load with R² 0.84,
  far above weekday averages.
- `SupplyStack([Unit(...)])` is the merit order: marginal cost = heat rate ×
  fuel price + VOM + emission rate × carbon. `clear(load, fuel_prices,
  carbon_price)` returns the price, the marginal unit and unserved load per
  hour.
  - A stylized NYISO fleet, set from published capacities and not fitted,
    tracks July 2024 day-ahead energy prices with correlation 0.65 and the
    right level.
  - Clearing is vectorized NumPy: a year of hours against 500 units takes
    0.2 s, so it needs no C++.
- Not built: consensus "surprise" for storage reports (no free consensus
  data) and a generic supply/demand `Balance` sheet (nothing needs it yet).

### pricing

QuantLib's instrument/engine split, made immutable. You call
`engine.price(product, market)`, so the same product can be priced several
ways.

- **`Market`** holds the pricing snapshot: asof, rate, forwards, curves
  (for date-specific forwards), Black vols and correlations. It's
  immutable, and `bumped()` returns a new one.
- **Products** (frozen dataclasses):
  - `EuropeanOption` on a futures price;
  - `SpreadOption`, covering spark (heat rate as the ratio), crack and dark
    spreads;
  - `AveragePriceOption`, including seasoned ones with fixings already set;
  - `StorageContract` (capacity, rates, costs, start and end inventory);
  - `SwingContract` (min and max exercises over exercise dates);
  - `TollingAgreement` (a strip of daily spark spreads).
- **Engines:**
  - `Black76`, with analytic Greeks and `implied_vol`;
  - `Margrabe` (exact at zero strike);
  - `Kirk` (any strike);
  - `TurnbullWakeman` for APOs;
  - `MonteCarlo` (lognormal futures, or `model=` any `GaussianModel`, for
    options on futures under that model's dynamics);
  - `LSMC(kappa, sigma)` for storage and swing: least-squares Monte Carlo
    with a mean-reverting spot fitted to the curve, on an inventory grid,
    plus `intrinsic()`.
- **Validation:**
  - Kirk and Turnbull-Wakeman stay within 1% of Monte Carlo on a spark
    spread and a monthly APO.
  - Monte Carlo under Schwartz-Smith reproduces Black-76 with the model's
    exact futures volatility.
  - LSMC's intrinsic value equals an independent dynamic program, and it
    converges to that at zero volatility.
  - A swing with one right per date equals the strip of calls, and a forced
    exercise equals forward minus strike.
- `greeks(engine, product, market)` gives bump-and-reprice delta, gamma and
  vega for any engine.

### _core (C++ / nanobind)

- Three kernels, all sequential loops that NumPy can't vectorize:
  - the **Kalman filter** (`cpp/src/kalman.cpp`), about 200× faster than
    its Python oracle (`benchmarks/kalman_speed.py`);
  - the **Hamilton filter** (`hamilton.cpp`);
  - **LSMC backward induction** (`lsmc.cpp`), which values a one-year
    storage contract with 10k paths in about 2 s.
- Merit-order clearing was planned for C++, but vectorized NumPy clears a
  year × 500 units in 0.2 s, so it stayed in Python.
- **Random draws come from NumPy**, and kernels consume them. Path
  recursions vectorize across paths in NumPy at close to C speed, and
  drawing normals in C++ would tie results to each platform's libm. A C++
  RNG (Philox) is added only if profiling shows draw generation dominates.
- **Rule:** every kernel has a NumPy reference in `tests/reference/`, and the
  tests require the two to agree on identical random draws. The public API
  has a single path.

### kdb+/q

- `interop/kdb.py`, under the optional extra `commoditiesq[kdb]` (PyKX +
  pyarrow), provides:
  - `to_q(frame)` and `from_q(table, dataset)`;
  - `to_kdb(conn, frame, table)` and `from_kdb(conn, query, dataset)` for any
    PyKX connection (`pykx.SyncQConnection` to a tickerplant or HDB, or
    embedded `pykx.q`).
- **Round trips:** every canonical dataset survives Polars -> q -> Polars
  unchanged. q has no time zones and no null string, so `*_utc` columns are
  sent as naive UTC and restored, and empty strings and `0n` come back as
  null.
- **Unlicensed mode is enough:** it covers conversions and IPC, which is
  what CI runs.
- **No registry fetcher:** kdb is reached with `from_kdb` and a query rather
  than a `cq.get` vendor, because a user's kdb schema is their own.
- **NumPy allocator:** importing PyKX normally swaps NumPy's process-wide
  allocator for q's, and freeing large arrays afterwards crashed the test
  process on Windows. `interop/kdb.py` sets `PYKX_NO_ALLOCATOR` before
  importing PyKX.
- **Native q:** `q/cq.q` has `.cq.ncdf`, `.cq.black76` and `.cq.flat` (the
  flat curve lookup). Tests compare them with the Python versions, but they
  need a licensed q and are skipped otherwise, so the q code is unverified
  until it runs against a kdb+ license.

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
