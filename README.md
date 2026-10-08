# CommoditiesQ

Quantitative commodity modeling for Python, with performance-critical code in C.

CommoditiesQ gives one consistent interface to the main energy markets
(crude oil, natural gas and power) and builds three layers on top of it:
supply and demand fundamentals, stochastic price and forward-curve models,
and the derivatives and physical assets priced from them.

> **Status: planning.** The repo is private while the first pieces come together.
> Nothing below is built yet. See [CONTRIBUTING.md](CONTRIBUTING.md) for how we work.

## Why

Commodities trading is moving toward quant methods, but the open-source Python
tooling hasn't kept up:

- Commodity coverage in general quant libraries is thin, and what exists is
  hard to use from Python.
- Supply-stack (merit-order) power price models are almost all proprietary.
- Fundamentals (inventories, load, generation mix) and price models usually
  live in separate notebooks. Nothing links them.
- Storage and swing valuation is too slow in pure Python, so there's a real
  reason to write that part in C.

## Architecture

```
            ┌─────────────────────────────────────────────┐
            │  4. Derivatives & assets                     │
            │     options, spreads, storage, swing         │
            └──────────────▲──────────────────▲───────────┘
                           │                  │
   ┌───────────────────────┴──┐   ┌───────────┴──────────────────┐
   │  2. Supply & demand       │──▶│  3. Stochastic curves         │
   │     inventories, stacks,  │   │     spot models, forward      │
   │     load, equilibrium     │   │     curves, calibration       │
   └───────────────▲───────────┘   └───────────▲──────────────────┘
                   │                           │
            ┌──────┴───────────────────────────┴──────┐
            │  1. Energy resources                     │
            │     specs, units, calendars, data        │
            └──────────────────────────────────────────┘
                     C kernels underneath 2–4: simulation,
                     calibration loops, market clearing, LSMC
```

### 1. Energy resources (the base layer)

One object per market, so everything above works with any resource.

| Resource | Benchmarks | Units | Data sources |
|---|---|---|---|
| Crude oil | WTI (CL), Brent | $/bbl | CME/ICE settlements, EIA inventories |
| Natural gas | Henry Hub (NG), regional basis | $/MMBtu | CME, EIA storage report |
| Power | ISO zones (NYISO first, then PJM, ERCOT) | $/MWh, DA & RT | ISO public data |
| Later | Coal, RGGI/EU carbon, refined products (RB, HO) | | |

This layer holds contract specs and expiry calendars, unit and heat-rate
conversions, and data adapters that return one tidy format.

### 2. Supply & demand

- **Storable commodities (crude, gas):** the inventory → convenience yield →
  curve shape link (contango vs. backwardation), plus seasonal storage cycles.
- **Power:** a merit-order supply stack (capacity × heat rate × fuel price +
  variable costs) cleared against weather- and load-driven demand. The price
  comes from fundamentals, and spark/dark spreads come out of it naturally.
- **Equilibrium:** supply and demand curves that shift with scenarios
  (outages, weather, policy) to give price distributions, not just point
  forecasts.

### 3. Stochastic curves

A family of models with one shared interface, not a single model.

- **Spot models:** mean reversion (Schwartz 1-factor), two-factor
  short/long-term (Schwartz–Smith), stochastic convenience yield
  (Gibson–Schwartz), jump diffusion for power spikes, and regime switching.
- **Seasonality** for gas and power.
- **Forward curves:** building curves from futures strips, closed-form
  forwards per model, and multi-factor (PCA) curve dynamics.
- **Calibration:** Kalman-filter maximum likelihood to futures curves, and
  fits to historical data. Each fit is compared against a naive benchmark.
- **The link to layer 2:** model parameters (convenience yield,
  mean-reversion level) can be driven by fundamentals instead of fixed.

### 4. Derivatives & assets (later)

Black-76, spread options (crack, spark, calendar) via Kirk's approximation
and Monte Carlo, gas storage and swing contracts by least-squares Monte Carlo,
and power plant tolling valued as spread options.

## Milestones

Each milestone ships something usable end to end, not one layer in isolation.

| | Goal | Delivers |
|---|---|---|
| **M0** | Foundations | Package layout, C build on Linux/macOS/Windows, CI, the resource interface |
| **M1** | Resources + data | Crude, gas and power resource objects, EIA and NYISO adapters, unit conversions |
| **M2** | First curves | Spot model interface, two or three models, curve construction from futures, simulation in C |
| **M3** | Fundamentals | Inventory/convenience-yield analysis, power merit-order stack on NYISO |
| **M4** | Linking layers | Fundamentals-driven curve models, scenario price distributions |
| **M5** | Derivatives & assets | Options, spreads, storage via LSMC |

## Open questions for the team

- Which power market goes first after NYISO: PJM, ERCOT or CAISO?
- Data: free sources only (EIA, ISOs, settlement prices), or adapters for paid
  feeds too?
- Should the API take pandas objects, or stay NumPy-only at the core?
- How should the C part be packaged for users: ctypes with a built shared
  library, or compiled wheels?
- Who owns which layer?

## Tooling

C11 compiled with gcc or clang (on Windows, WinLibs GCC via
`winget install BrechtSanders.WinLibs.POSIX.UCRT`), Python 3.10+, NumPy.
