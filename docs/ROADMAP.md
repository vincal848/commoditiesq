# CommoditiesQ roadmap

Each milestone delivers something usable end to end. Its "done when" column
is its acceptance test. See [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

## Milestones

| | Milestone | Done when |
|---|---|---|
| **M0** ✅ | Foundations | A scikit-build-core + CMake + nanobind skeleton. cibuildwheel builds abi3 wheels on Linux, macOS and Windows in CI. ruff, strict mypy, pytest, pre-commit and import-linter run in CI. Canonical schemas exist. |
| **M1** ✅ | Instruments & curves core | `Commodity`, `ContractSpec` and calendars for CL, BZ, NG, HO, RB and ISO power blocks. Expiry dates are tested against published exchange calendars. `ForwardCurve` supports interpolation and power shaping. |
| **M2a** ✅ | Data framework + keyless T0 + weather | Dataset/fetcher/registry API and `cq.get`, the download cache, fetchers for FRED (EIA spot prices), NOAA GHCNh (station observations), Open-Meteo (archived GFS forecasts) and CFTC COT, plus degree days, regions, normals and forecast revisions. |
| **M2b** ✅ | Remaining T0 vendors | ISO prices via gridstatus (`power_lmp`: NYISO, ISO-NE, CAISO, MISO, ERCOT; DA and the real-time markets each ISO publishes). EIA keyless history files: `inventories` (gas storage by region, crude, Cushing, SPR, gasoline, distillate) and `futures_settlements` (NYMEX CL/NG contracts 1-4, 1983 to April 2024, when EIA stopped publishing them). The CL expiry calendar is verified against 14 years of EIA's own rolls. Deferred: PJM (needs a free PJM API key), EIA API v2 (needs a free key; the keyless files cover the same series), raw NWP via herbie (heavy GRIB stack; Open-Meteo covers GFS for now). |
| **M3** ✅ | Stochastic library v1 | GBM, Schwartz 1F, Schwartz–Smith, Lucia–Schwartz (one GaussianModel base: exact simulation, closed-form forwards) and MRJD (exact jump simulation). C++ Kalman filter (bit-identical to its Python oracle and equal to the exact joint density, about 200× faster). Kalman calibration on real EIA CL and NG panels beats the naive benchmarks. A Philox C++ RNG was dropped as unneeded: draws come from NumPy (see ARCHITECTURE). |
| **M4** ✅ | Pricing v1 | Black-76 (Greeks, implied vol), Margrabe, Kirk, Turnbull–Wakeman and Monte Carlo engines (lognormal or under any GaussianModel), each checked against an exact identity or Monte Carlo. The T1 vendors are deferred because they need credentials: CME (DataMine license), ICE (end-of-day license), ENTSO-E and GIE (free API keys), EEX (license). |
| **M5** ✅ | Fundamentals | Storage against the 5-year range (ISO-week matched), implied convenience yield (spot and calendar-spread forms), theory of storage confirmed on EIA NG data, `DemandModel` (R² 0.84 on NYISO daily load), `SupplyStack` merit order tracking NYISO July 2024 day-ahead energy prices (corr 0.65, untuned fleet). New `load` dataset (gridstatus). |
| **M6** ✅ | Models v2 + assets | Gibson–Schwartz (equal likelihood to Schwartz–Smith on CL, as their equivalence requires), PCA and Clewlow–Strickland curve models (martingale forwards; CL level factor 97.9%), regime switching with a C++ Hamilton filter (equal to the brute-force sum over regime paths), and LSMC storage and swing in C++ (intrinsic equals an exact dynamic program; swing identities hold) plus tolling. The T2 vendors (Bloomberg BLPAPI, LSEG, IBKR) are deferred: each needs a licensed terminal or a running gateway. |
| **M7** ✅ | kdb+/q | PyKX bridge: `to_q` and `from_q` (every canonical dataset round-trips exactly, in unlicensed mode), and `to_kdb` and `from_kdb` over any PyKX connection. NumPy allocator crash found and avoided (`PYKX_NO_ALLOCATOR`). `q/cq.q` has native Black-76 and a flat curve lookup; its tests need a licensed q, so it is **unverified** until run with one. A registry-style kdb fetcher was dropped (a user's kdb schema is their own; `from_kdb` takes a query). |

## After M7 (v0.1.0)

| | Item | Result |
|---|---|---|
| **N1** ✅ | Weekly gas storage estimate | NOAA CPC degree days (new `degree_days` dataset) drive `StorageModel`; walk-forward MAE 18.8 Bcf vs 30.9 for the 5-year average. |
| **N2** ✅ | Point-in-time backtest | `PointInTime` views by `available_utc`, fills strictly after the decision. NG storage-report event study: 294 round trips, t = 0.06, no edge. |
| **N3** ✅ | Risk | Full-revaluation historical and Monte Carlo VaR/ES, delta-normal, factor exposures, Kupiec test, `Future` product. |
| **N4** ✅ | Storage hedging | Intrinsic plan, forward hedge, bump-and-revalue LSMC deltas per month. |
| **N5** ✅ | Units | Volume/energy conversions by commodity heat content, heat rates, crack and spark spreads. |
| **N6** ✅ | Smooth curve | Maximum-smoothness daily forward curve that reprices every contract, optional seasonal prior. |
| **N7** ✅ | Curve utilities | Continuous futures (ratio, difference, none), `spread`, `roll`, `to_arrow`. |
| **N8** ✅ | Tolling with start-up costs | LSMC with on/off state and start costs; analytic engines refuse start costs. |
| **N9** ✅ | MISO and SPP | Peak/off-peak blocks for both ISOs. |
| **N10** ✅ | RGGI auctions | `allowance_auctions` dataset from the RGGI results table. |
| **N11** ✅ | Docs site | mkdocs + API reference, five examples on live data. |
| **N12** ✅ | Release prep | MIT license, changelog, v0.1.0, `twine check` passes. Not uploaded: `Private :: Do Not Upload` classifier. macOS wheels on manual CI runs. |
| **N13** ✅ | LSMC speed | Path-major kernel, 2.07 s → 0.87 s per valuation; threaded deltas 75 s → 14 s. |

## Thin areas filled (P1-P6)

| | Item | Result |
|---|---|---|
| **P1** ✅ | Evaluation toolkit | One module for every forecast: MAE/RMSE/MASE, pinball, CRPS, Diebold-Mariano (HLN correction), Mincer-Zarnowitz, interval coverage, walk-forward splits with an embargo. Each statistic checked against an independent oracle. |
| **P2** ✅ | Oil balance | New `petroleum_supply` dataset (WPSR Table 1, keyless). Identities close to rounding: the residual is EIA's adjustment (max gap 2 kb/d). Negative result: flow-by-flow forecasts tie the 5-year average for commercial crude (603 vs 605 kb/d MAE) and lose to it for products. |
| **P3** ✅ | Coal | ICE API2 Rotterdam and Newcastle specs (expiries match ICE for 63 months), 6,000 kcal/kg NAR heat content, dark spread, `fuel_receipts` dataset (EIA-923) and MMBtu-weighted delivered costs. CME's Central Appalachian future was delisted in 2017, so it is not modeled. |
| **P4** ✅ | Calibrated supply stack | Fleet from EIA-860 capacity and EIA-923 plant heat rates; walk-forward calibration. NYISO summer 2024: price shape tracked better than the hand-set fleet (corr 0.66 vs 0.47), no significant MAE difference; with the price cap as a scarcity indicator, MAE 7.1 vs 7.9 (DM p < 1e-9). Did not transfer to CAISO (MAE 52 vs 20 for the training mean even on net load): gas basis, imports, hydro and batteries are not modeled. ERCOT historical load now needs an ERCOT API key. |
| **P5** ✅ | Carbon | RGGI price-control schedules through 2037 (agree with all 73 auctions), a floored random walk (out-of-sample 80% intervals cover 80.4%; point forecast ties the random walk), CCR trigger probability, California-Quebec auctions from CARB's PDF. |
| **P6** ✅ | Europe | TTF, NBP, EUA and German power specs (expiries match ICE for 134, 83, 18 and 122 months), UK business-day calendar, EU peak/base blocks, keyless day-ahead prices from Energy-Charts for the CC BY zones. ENTSO-E and GIE wait on keys. |

## Additions after the review (A1-A14)

| | Item | Result |
|---|---|---|
| **A1** ✅ | Vol surfaces | SVI smile per expiry, total variance interpolated in time; butterfly and calendar arbitrage checks; calibration from option prices; Black-76, Turnbull-Wakeman and Monte Carlo read the smile at their strike. Prices round-trip through vols and the surface to 1e-6. |
| **A2** ✅ | Tenor risk and stress | Delta per delivery period (buckets sum to the parallel delta); parallel, twist and historical scenarios with vol shifts, by full revaluation. |
| **A3** ✅ | Futures backtest | Whole contracts, rolls before expiry, commission and slippage ticks, margin, interest. One CL contract held 2021-2023 equals the difference-adjusted continuous series exactly. |
| **A4** ✅ | Storage realism | Ratchets (rates by fill level) and fuel retention in the LSMC kernel, still bit-identical to the reference; hedges buy injections gross of fuel. |
| **A5** ✅ | Basis curves | Location curve = benchmark + basis; historical monthly and seasonal basis from spot or LMP series (local months for power). |
| **A6** ✅ | CFTC shutdown calendar | Reports delayed by the 2013, 2018-19 and 2025 shutdowns stamped on their publication dates (CFTC 6745-13, 7864-19, 9147-25). |
| **A7** ✅ | Datastream | `futures_settlements` from WRDS exports, read locally and never cached; CL 2015-2023 matches EIA on all 4,506 common contract-days. |
| **A9** ✅ | Shortcuts | `cq.curve`, `cq.market`, `cq.price`, `cq.greeks`: forwards, curves, realised vols and correlations and the Treasury curve from data on or before a date, in one call. |
| **A10** ✅ | American options | Smoothed binomial tree (default), Bjerksund-Stensland 2002 (within 0.2% of the tree to a year, 0.5% to two) and Barone-Adesi-Whaley. |
| **A11** ✅ | Discount curve | Treasury constant-maturity yields bootstrapped to zero rates; every engine discounts on it. |
| **A12** ✅ | PnL explain | Delta by delivery bucket, gamma, vega, cross terms (vanna, volga, cross-gamma, charm), theta, rates, unexplained; 0.2% residual on a real CL option book day. |
| **A13** ✅ | Tutorials | Six worked pages, every code block run by the tests. |
| **A14** ✅ | Research building blocks | Point-in-time roll yield, constant-tenor curves, curve shape, rolled returns, COT positioning; IC and decay, turnover, probabilistic and deflated Sharpe (calibrated: about 5% false positives on the best of 20 no-skill strategies, where the plain PSR passes over half); signal returns with the settle lag. Measurements and tests only, no signals. |
| **A15** ✅ | Metals, ags and FX | COMEX gold, silver, copper; LME copper and aluminium; CBOT corn, soybeans, wheat; ICE sugar, coffee, cocoa (expiries from the exchange rulebooks, listed months, prices in cents). FRED FX rates, `Market.fx`, a currency per position so books add up in dollars, an exact fx line in the PnL explain, fx stress shocks, curve conversion. |
| **A16** ✅ | Term-structure vol | Samuelson and seasonal vol with exponential inter-contract correlation, closed-form Black vols and terminal correlations, a fit to settlements (null and power tested on simulated curves), calendar spread options through Kirk and Margrabe. |
| **A17** ✅ | Weather derivatives | CME HDD/CDD/CAT indices and strips, futures and capped options, burn analysis with detrending, a daily temperature model with a closed-form expected index (checked against simulation), fit null- and power-tested. |
| **A18** ✅ | Desk operations | Blotter and daily MTM with telescoping day PnL, limits with warn/breach by root and book, historical stress library, SPAN-grid initial margin estimate. |
| **A19** ✅ | Bring your own data | Conform frames and files to any dataset, user vendors behind `cq.get`, vendor ticker parsing, custom contract specs. |
| **A20** ✅ | Hedging | Minimum-variance and multi-instrument ratios, cross-hedge ranking, rolling point-in-time ratios with out-of-sample effectiveness (null-tested), contract orders, strip and stack hedges, roll timing. |
| **A21** ✅ | Exchange files | Option settlements to implied-vol surfaces (round-trip to 1e-6), exchange margin tables to outright margins and SPAN-grid scan ranges. |
| **A22** ✅ | Counterparty credit | Commodity swaps; exposure simulation per netting set with collateral; EE, PFE, EPE, effective EPE, CVA (closed-form checks on forwards and options). |
| **A23** ✅ | Freight and LNG | FFAs as swaps on Baltic indices, voyage economics and arbitrage, LNG netbacks and the cargo cancellation option (checked against simulation). |
| **A24** ✅ | Power valuation | Battery dispatch by LP (equal to brute force), FTR/CRR burn by block, capture prices, capacity revenue. |
| **A25** ✅ | More pricing models | Heston (checked against Black and its own simulation; calibration), Dupire local vol (reprices the smile), options on swaps, real options with switching costs (a strip of calls when switching is free). |
| **A26** ✅ | Packaging | Stability and deprecation policy, public-API snapshot test, release and docs workflows that publish nothing unless asked (PyPI blocked while marked private), gallery. |
| **A8** ✅ | Network tests | `http.get` retries and failures, and each fetcher's requests, tested offline. |

Still open: data vintages (first-release values for revised series), which wait on a free
FRED API key for ALFRED.

## Blocked on credentials or licenses

Everything that can be tested without an account is built. These wait on the user:

| Item | Needs |
|---|---|
| CME settlements (DataMine) | CME DataMine license (CME prohibits scraping its site) |
| ICE end-of-day, EEX | exchange data licenses |
| ENTSO-E (EU power), GIE AGSI+ (EU gas storage) | free API keys (registration) |
| ERCOT historical load and prices via gridstatus | free ERCOT Public API subscription key |
| EEX contract data and settlements | EEX license (ICE Endex German power is modeled instead) |
| Energy-Charts prices outside the 16 CC BY zones | licensed only for private use: ask EPEX SPOT |
| PJM via gridstatus | free PJM Data Miner API key |
| EIA API v2 | free EIA key (the keyless history files cover the same weekly series) |
| Bloomberg BLPAPI, LSEG, IBKR | licensed terminal or a running TWS / IB Gateway (LSEG Datastream futures are read from WRDS exports, A7) |
| Data vintages (ALFRED) | free FRED API key |
| q/cq.q verification | a kdb+ license (free personal edition via registration) |
| EIA weekly coal prices | not added: EIA republishes them under an S&P Global license |
| Raw NWP ensembles via herbie | not blocked, deferred: heavy GRIB stack (eccodes/cfgrib); Open-Meteo covers GFS |

## Vendor targets

Connecting vendors takes time, so they come in tiers.

| Tier | Target | Vendors | Access | Approach |
|---|---|---|---|---|
| **T0: free core** | M2 | EIA API v2, NOAA (GHCNh obs, GFS/HRRR on AWS), Open-Meteo, CFTC COT, FRED, US ISOs (NYISO, PJM, ERCOT, CAISO, MISO, ISO-NE, SPP) | free or free key | ISOs via gridstatus, NWP via herbie, the rest custom |
| **T1: exchanges & Europe** | M4 | CME settlements via DataMine (licensed; CME prohibits scraping its site), ICE end-of-day, ENTSO-E, GIE AGSI+, EEX | free key or exchange license | ENTSO-E via entsoe-py, the rest custom |
| **T2: terminals & brokers** | M6 | Bloomberg BLPAPI, LSEG Data Platform, Interactive Brokers | your license | vendor SDKs as optional extras |
| **T3: energy specialists** | after M7 | S&P Platts, Argus, Wood Mackenzie/Genscape, Kpler/Vortexa, DTN/Speedwell/Atmospheric G2, ECMWF commercial | subscription | vendor APIs |

Notes:
- Open-Meteo's free tier is non-commercial, so use it for research only.
- Every fetcher ships with recorded-response fixtures, so CI never needs
  keys. A live smoke test runs only when `CQ_<VENDOR>_API_KEY` is set.

## Testing rules (all milestones)

- C++ kernels must match their NumPy references (`tests/reference/`) on
  identical random draws.
- Under the risk-neutral measure, every model's average simulated price must
  reprice its own closed-form forward curve.
- Calendars are checked against published exchange expiry dates.
- Fetchers are tested against recorded fixtures.
- Every forecast or calibration is compared with a naive baseline (random
  walk, flat curve).
- Every test is checked once by breaking the code on purpose and confirming
  it fails.

## Reuse from existing projects

| From | Into |
|---|---|
| `wt-oil/roll.py`: CME WTI expiry rule, checked against 8 published dates | `instruments/calendars.py` |
| `nyiso-grid/src/nyiso/ingest/mis_client.py`: httpx backoff, atomic `.part` writes, `may_be_incomplete()` | `data/http.py`, `data/cache.py` (`is_final`) |
| `nyiso-grid/src/nyiso/ingest/external.py`: EIA Henry Hub, NOAA GHCNh, Open-Meteo, `available_utc` | `data/fetchers/{eia,noaa,open_meteo}`, `core/schemas.py` |
| `nyiso-grid/src/nyiso/ingest/hrrr.py`: HRRR Zarr from S3, grid-to-zone aggregation | `weather/forecast.py`, `weather/regions.py` |
| `wt-oil/forecast.py`, `metrics.py`: walk-forward, Diebold–Mariano, MASE | model evaluation (M3, M5) |
| `term-structure-modeling/docs/VALIDATION.md`: closed-form vs simulated tables | golden values for OU-type tests |
| branch `draft/schwartz-smith` | superseded by `models/gaussian.py` (its closed-form forward is now a test oracle) |
| `market-microstructure` pyproject, pre-commit and CI | M0 tooling |
