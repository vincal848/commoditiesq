# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/) (0.x: the API may still change).

## [Unreleased]

### Added

- **Packaging:** an API stability and deprecation policy (`docs/stability.md`,
  `core.deprecation.deprecated` warning with FutureWarning), a public-API snapshot test that
  fails on unreviewed additions or removals, manual `release` (sdist and wheels; PyPI upload
  opt-in and refused while the package is marked private) and `docs` workflows (Pages deploy
  opt-in), and a gallery page.
- **More pricing models:** `Heston` on futures (Lewis's single integral with the "little trap"
  characteristic function; `Heston.calibrate` to implied vols); Dupire `local_vol` from any
  `VolSurface` and the `LocalVolMC` engine for European and average-price options;
  `SwapOption` (options on commodity swaps) with `SwaptionBlack`; real options on an
  operating asset (`OperatingAsset`, `value_operating_asset`: mothball, reopen and abandon on a
  lattice, with the switching thresholds). `VolSurface.w_at` gives total variance by year
  fraction.
- **Power valuation:** `commoditiesq.power` with battery storage `dispatch` (exact LP by HiGHS:
  efficiencies, state-of-charge limits, degradation cost, a daily cycle cap, the end state) and
  `value_by_day`; `ftr_burn` and `ftr_value` for FTR/CRR obligations and options from day-ahead
  congestion by block; `capture_prices` (capture price and rate of a generation profile);
  `capacity_revenue` with accreditation.
- **Freight and LNG:** `commoditiesq.freight` with FFAs on Baltic indices (`ffa`, `ffa_strip`:
  swaps fixing on every publication day, so pricing, hedging and exposure apply), Worldscale
  conversion, voyage cost, time-charter equivalent, days at sea, freight-adjusted `arbitrage`,
  LNG `shipping_cost_per_mmbtu`, `netback`, `us_fob_cost` (115% Henry Hub plus fee) and
  `cargo_option`, the US offtaker's right to lift or cancel a cargo (fee sunk) as a spread option.
- **Commodity swaps:** `CommoditySwap` (fixed for floating on the average of a period's
  fixings), `swap_strip` (one swap per month) and the `SwapValue` engine (the `cq.price` default).
- **Counterparty credit:** `commoditiesq.credit` simulates a netting set's value forward (one
  lognormal factor per commodity curve, correlated; trades revalued by their own engines; swap
  and APO fixings set from the path; paid trades dropping out), with collateral (threshold,
  minimum transfer, independent amount, the grid step as margin period of risk); EE, PFE, EPE and
  effective EPE (Basel CRE53), and `cva` from a CDS spread.
- **Exchange files:** `option_settlements` and `exchange_margins` datasets (load them with
  `data.conform` from exchange, DataMine or vendor files; C/P kinds and vendor underlyings
  normalized); `surfaces_from_settlements` turns a day's out-of-the-money option settles into
  implied vols and SVI surfaces, `with_surfaces` puts them into a Market; `outright_margins`
  charges each future the exchange's rate for its delivery month (a later notice overrides only
  the months it covers), and `implied_scan_ranges` scales `span_margin` to the exchange's rates.
- **Hedging:** `commoditiesq.hedging` with minimum-variance `hedge_ratio` (effectiveness,
  standard error), `multi_hedge`, `cross_hedge_candidates`, point-in-time `rolling_hedge` with
  out-of-sample effectiveness, `to_contracts`, `strip_hedge` and `stack_hedge` by delivery month,
  and `roll_schedule` (when open interest or volume moves to the next contract).
- **Bring your own data:** `data.conform` and `data.read_files` put any frame or CSV, Parquet or
  Excel export into a dataset's schema (renames, types, time zones, an explicit publication
  stamp, delivery dates from tickers); `data.register_source` makes a function a vendor for
  `cq.get` and `cq.market` (optionally never cached); `instruments.parse_ticker` reads exchange,
  Bloomberg and Refinitiv codes (one-digit years by the row's trade date);
  `instruments.register_spec` adds contracts the library does not list. A docs page.
- **Desk operations:** `commoditiesq.desk` with a trade `Blotter` and `mtm_report` (value, cost,
  unrealized and day PnL in dollars per trade; `book_summary`), `Limit` and `limit_report` (net
  and gross dollar delta, vega, historical VaR, notional, by root or book, with warn and breach),
  a library of historical stress windows (`HISTORICAL`: 2008, 2014, 2020, Uri, 2022 invasion,
  2022 European gas) built from your own price history, and `span_margin`, an initial-margin
  estimate on CME's 16-scenario SPAN grid with spread charges and short option minimums
  (`scan_range_from_history`). A tutorial runs a book through all of it.
- **Weather derivatives:** `WeatherIndex` (HDD, CDD, CAT on CME's definition), `monthly` and
  `strip` periods, `WeatherFuture` and `WeatherOption` (with caps; $20 a point), `burn` and
  `burn_price` (with detrending), and `TemperatureModel`: seasonal mean and trend with a
  mean-reverting daily anomaly, an exact expected index given today's temperature (observed days
  of the period counted as they are) and simulated option prices.
- **Term-structure vol:** `TermVol` (Samuelson decay from sigma_0 at delivery to sigma_inf,
  a delivery-month season, correlation decaying with delivery distance), with closed-form Black
  vols and terminal correlations, fitted to settlements alone (`TermVol.fit`; on 2015-2024 NG,
  63% at delivery against 38% far out). `TermVol.market` writes it into a Market as per-contract
  surfaces and correlations, so Kirk and Margrabe price calendar spread options
  (`calendar_spread`) on it; `contract_vols`; a tutorial.
- **Metals and agriculture:** COMEX gold, silver and copper, LME copper and aluminium (monthly
  third-Wednesday prompts), CBOT corn, soybeans and wheat, ICE sugar, coffee and cocoa, with
  listed months. `ContractSpec.currency`, `price_scale` and `point_value` handle prices quoted in
  cents and pence.
- **FX:** `fx_rates` dataset (FRED H.10, keyless, US dollars per unit, yen-style quotes
  inverted) and `cq.fx_rates`; `Market.fx` and `fx_rate`; `Position.currency`, so
  `portfolio_value`, VaR and stress tests add up a multi-currency book in dollars; an `fx` line in
  `pnl_explain` (exact: q v1 (fx1 - fx0), price lines at the start rate); `Scenario.fx_shocks` and
  `shocked(fx_returns=...)`; `ForwardCurve.in_currency` and `quote_currency`. `cq.market` fetches
  the rates its non-dollar roots need.
- **Research building blocks:** term-structure measures (`roll_yield`, `tenor_curve`,
  `curve_shape`, `rolled_returns`) and COT `net_positioning`, all stamped point in time;
  evaluation tools (`information_coefficient`, `ic_decay`, `turnover`, `probabilistic_sharpe`,
  `deflated_sharpe`); `signal_returns` with a default lag of 2 (a settle-based signal cannot
  trade at its own settle), `vol_scaled` and `summary`; a research tutorial. No signals.
- **Tutorials:** spread and calendar options, gas storage and its hedge, stress testing a book,
  a futures backtest, fitting a curve model. Every code block runs in the test suite.
- **PnL explain:** `pnl_explain` splits each position's PnL between two markets into delta (by
  delivery bucket), gamma, vega, cross (vanna, volga, cross-gamma, charm), theta, rates and
  unexplained; `explain_summary` and
  `explain_series` for book totals and daily series.
- **Discount curve:** `DiscountCurve` bootstrapped from Treasury constant-maturity yields (bills
  and par bonds reprice exactly), `Market.discount_curve` (read by every engine, LSMC included),
  `cq.discount_curve`, and `cq.market` attaching the curve by default.
- **American options:** `AmericanOption` (listed CME energy options are American), priced by a
  Cox-Ross-Rubinstein tree (`Binomial`, the `cq.price` default) or Barone-Adesi-Whaley
  (`BaroneAdesiWhaley`, within about 0.4% of the tree to six months), and Bjerksund-Stensland
  2002 (`BjerksundStensland`: within 0.2% to a year and 0.5% to two years, 0.1 ms a price).
- **Shortcuts:** `cq.curve`, `cq.market` (forwards, curves, realised vols and correlations, FRED
  rate, all point in time), `cq.price` and `cq.greeks` with default engines; a quickstart page.
- **Rates:** `interest_rates` dataset (FRED 3-month bill, SOFR, fed funds), `cq.risk_free_rate`.
- **Vol surfaces:** `VolSurface` (an SVI smile per option expiry, total variance interpolated in
  time), `SVI` fitting with butterfly and calendar arbitrage checks, `VolSurface.calibrate` and
  `engines.implied_vols` from option quotes. `Market.surfaces`: Black-76, Turnbull-Wakeman and
  Monte Carlo read the smile at their strike, spread engines the at-the-money vol at expiry;
  vega bumps and VaR vol shifts move the whole surface.
- **Tenor risk and stress tests:** `bucket_deltas` (dV/dF per delivery period and the flat
  forward; buckets sum to the parallel delta), `Scenario` with `parallel`, `twist` and
  `from_history` constructors, and `stress` (full revaluation, worst first).
- **Futures backtest:** `run_futures` trades whole contracts per root, rolls the held contract
  `roll_offset` business days before expiry, charges commission and slippage ticks per side,
  accrues interest on equity and reports initial-margin breaches; `contracts_for` sizes by
  notional. A held CL contract matches the difference-adjusted continuous series exactly.
- **Storage realism:** `StorageContract` ratchets (injection and withdrawal rates by fill level)
  and `fuel` retained on injection, in the LSMC kernel (still bit-identical to the reference) and
  the intrinsic plan; `StoragePlan.purchases` and `hedge` buy injections gross of fuel.
- **Basis curves:** `with_basis` (location curve = benchmark + basis by delivery period),
  `monthly_basis` from two spot or LMP series (local months for power), `seasonal_basis` and
  `basis_curve` (a seasonal prior when no basis is quoted).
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

- **Datastream:** `futures_settlements` from LSEG Datastream WRDS exports (vendor `datastream`),
  read from `$CQ_DATASTREAM_DIR` and never cached (licensed data). On 2015-2023 CL it matches
  EIA's contract 1 and 2 settlements on every common contract-day.
- **CFTC release calendar:** reports held back by the 2013, 2018-19 and 2025 government
  shutdowns are stamped on their actual (or, for 2013, latest announced) publication dates.

### Changed

- **SVI:** `SVI.fit` uses the quasi-explicit calibration (Zeliade 2009: the three linear
  parameters solved exactly for each m and sigma) before a short polish: a 15-quote smile fits in
  0.1 s instead of up to 27 s, with the same fits on the existing tests.
- **Backtest:** `run` fills at the first price formed at or after the decision (`observed_utc`) and
  published after it. Prices need an `observed_utc` column; pass `observed=None` only for prices
  published as they form. `BacktestResult.sharpe` samples equity daily (`every="1d"`).
- **Evaluation:** `mincer_zarnowitz` uses a Newey-West (HAC) Wald test by default, with the Andrews
  (1991) bandwidth; `cov="iid"` keeps the classical F test.
- **LSMC:** `deltas` default `rel_bump` is 1e-2 (was 1e-4, which differenced Monte Carlo noise).
  Storage rates and inventories must sit on the inventory grid; off-grid values raise instead of
  being rounded.
- **Curves:** `ForwardCurve.spread(other, ratio=1.0)` matches delivery periods instead of labels, so
  cross-commodity spreads work, and checks units and as-of dates.
- **Build:** the C++ core compiles at -O3 (nanobind's `NOMINSIZE`); it was -Os.

### Fixed

- The futures backtester valued contracts by size alone, so NBP (quoted in pence) PnL, costs and
  margin came out a hundred times too large. It now uses `point_value`.
- Stress scenarios and VaR shocks on a root ("CL") left contracts priced by code ("CLM24", as
  `cq.market` keys them) unmoved; they now move at their own point on the curve.
- Bump-and-reprice Greeks ignored the forward bump for engines that read `Market.curves` (Kirk,
  Margrabe, Turnbull-Wakeman, Monte Carlo spreads and APOs), reporting zero delta.
- Model-based Monte Carlo evaluated the seasonal term at `phase0 + (T - t)` instead of `phase0 + T`,
  so Lucia-Schwartz options on futures were priced on a shifted cycle.
- `Black76.greeks` raised ZeroDivisionError at expiry or zero vol.
- Backtest marks: prices sharing a timestamp are applied before marking, and a filled position is
  never valued at 0 before its own price row.
- The data cache froze empty responses and rows not yet public; EIA-860, EIA-923, CARB and EIA
  futures were treated as final one day after the query end.
- gridstatus load was stamped available 15 minutes after its interval start, not its end.
- CFTC releases for as-of dates moved off Tuesday landed on Saturday or Sunday.
- Diebold-Mariano and Mincer-Zarnowitz broadcast error series of different lengths.
- ICE Brent contracts before March 2016 used the current expiry rule.
- Ratio back-adjustment through a non-positive settle flipped the sign of history; it now raises.
- The smooth curve of a single contract was an arbitrary ramp (singular system); it is now flat.
- VaR gave a zero shock to any underlying missing from the returns or names; it now raises.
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
