# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/) (0.x: the API may still change).

## [Unreleased]

### Added

- **Evaluation:** `commoditiesq.evaluation` with point and probabilistic scores, Diebold-Mariano,
  Mincer-Zarnowitz, interval coverage and walk-forward splits; Kupiec moved here (risk re-exports it).
- **Oil:** `petroleum_supply` dataset (EIA WPSR Table 1), balance identities and a weekly
  stock-change estimate.
- **Coal:** ICE API2 Rotterdam and Newcastle futures, dark spread, `fuel_receipts` (EIA-923) and
  delivered fuel costs.
- **Power:** `generators` (EIA-860) and `plant_generation` (EIA-923) datasets, `build_fleet` and
  `calibrate_stack`.
- **Carbon:** RGGI reserve price and CCR/ECR schedules, `FlooredRandomWalk`, trigger probability,
  California-Quebec auctions (`carb` vendor, optional `carbon` extra).
- **Europe:** TTF, NBP, EUA and German power base futures, UK business-day calendar, EU bidding-zone
  blocks, `energy_charts` day-ahead prices.

### Fixed

- Diebold-Mariano returned a division by zero for identical forecasts.
- EIA file downloads accepted the HTML page EIA serves (status 200) for files that do not exist.
- ICE Futures Europe calendar now closes on Boxing Day (missing from python-holidays).

## [0.1.0] - 2026-10-08

First tagged version. Not published to PyPI (the package carries the
`Private :: Do Not Upload` classifier).

### Added

- **Build:** C++17 core via nanobind and scikit-build-core; abi3 wheels for
  Python 3.12+ on Linux and Windows (macOS on manual CI runs). Every kernel
  (Kalman, Hamilton filter, LSMC) is bit-identical to a pure-Python oracle in
  `tests/reference/`.
- **Instruments:** contract specs and expiry rules for CL, BZ, NG, HO, RB;
  power blocks for PJM, ERCOT, CAISO, NYISO, ISO-NE, MISO and SPP; unit
  conversion with commodity heat contents, crack and spark spreads.
- **Data:** `cq.get(dataset, vendor, ...)` over fetchers for EIA, NOAA
  (GHCNh, CPC degree days), Open-Meteo, CFTC, FRED, the US ISOs (via
  gridstatus) and RGGI auctions. Every row carries `available_utc`. Final
  data is cached in a scikit-learn-style data home.
- **Weather:** degree days, normals, forecast handling.
- **Curves:** `ForwardCurve` with flat, linear and smooth (maximum-smoothness)
  interpolation, power shaping, spreads, rolling and continuous futures.
- **Models:** GBM, Schwartz 1-factor, Schwartz-Smith, Gibson-Schwartz,
  Lucia-Schwartz, Clewlow-Strickland, PCA, MRJD, regime switching; Kalman
  maximum likelihood with statsmodels-style `FitResult`.
- **Fundamentals:** inventories against the 5-year range, implied convenience
  yield, demand from weather, merit-order `SupplyStack`, and a weekly gas
  storage estimate from degree days (walk-forward MAE 18.8 vs 30.9 Bcf for the
  5-year average).
- **Pricing:** Black-76, Margrabe, Kirk, Turnbull-Wakeman APOs, Monte Carlo
  spreads, and LSMC storage, swing and tolling (with start-up costs);
  intrinsic plans, hedges and bump-and-revalue deltas.
- **Risk:** historical, Monte Carlo and delta-normal VaR and ES, factor
  exposures, Kupiec backtest.
- **Backtest:** point-in-time harness (`PointInTime`, `run`).
- **kdb+/q:** PyKX bridge and q versions of the core analytics.
- **Docs:** mkdocs site with API reference and five examples on live data.
