# Quickstart

Three calls cover the common path: a curve, a pricing market, a price.

```python
from datetime import date

import commoditiesq as cq
from commoditiesq.pricing import AveragePriceOption, EuropeanOption, SpreadOption

asof = date(2024, 4, 5)

curve = cq.curve("CL", asof)  # WTI forward curve from that day's settlements
market = cq.market(["CL", "NG"], asof)  # forwards, curves, vols, correlations, rate

call = EuropeanOption("CLM24", 90.0, date(2024, 5, 15), "call")
cq.price(call, market)  # Black-76
cq.greeks(call, market)  # delta, gamma, vega

spread = SpreadOption("CL", "NG", ratio=10.0, strike=50.0, expiry=date(2024, 6, 1))
cq.price(spread, market)  # Kirk (Margrabe at zero strike)

apo = AveragePriceOption("CL", 85.0, tuple(date(2024, 5, d) for d in range(1, 29, 3)))
cq.price(apo, market)  # Turnbull-Wakeman, fixing on the curve
```

## What `cq.market` fills in

| Field | From |
|---|---|
| `forwards` | each root's nearest contract (`"CL"`) and every listed contract by code (`"CLM24"`), from the last settlement on or before `asof` |
| `curves` | the root's `ForwardCurve`, for products that fix on delivery dates |
| `vols`, `correlations` | **realised**, from the last `window` (default 63) daily same-contract log returns, annualized with 252 days, per contract position |
| `rate` | the 3-month T-bill from FRED on that date, continuously compounded, unless `rate=` is given |

No option prices go into the vols. When you have implied vols, pass them (`vols={"CL": 0.38}`)
or attach a calibrated surface:

```python
from dataclasses import replace
from commoditiesq.pricing import VolSurface
from commoditiesq.pricing.engines import implied_vols

surface = VolSurface.calibrate(asof, implied_vols(option_quotes, asof, market.rate))
market = replace(market, surfaces={"CL": surface})
```

Everything is point in time: only settlements on or before `asof` are used, so the same calls
work inside a backtest.

## Data sources

`vendor="eia"` (the default) is keyless and covers CL and NG, nearest four contracts. For more
roots and longer curves, export Datastream futures from WRDS and pass `vendor="datastream"`
(see `commoditiesq.data.fetchers.datastream`). Storage, swing and tolling need an engine with
spot dynamics: `cq.price(contract, market, LSMC(kappa=5.0, sigma=0.5))`.

## Going further

The shortcuts sit on the full API: `cq.get` for any dataset, `ForwardCurve`, `Market`, the
engines in `commoditiesq.pricing.engines`, risk in `commoditiesq.risk` and backtests in
`commoditiesq.backtest`. See the [examples](examples.md) and the API reference.
