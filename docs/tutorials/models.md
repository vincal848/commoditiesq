# Fit a curve model

Schwartz-Smith (2000) splits the log futures price into a mean-reverting short-term factor
and a random-walk long-term level. Fit it to WTI by Kalman maximum likelihood, read the
fitted curve, and price an option under the model.

```python
import math
from datetime import date

import numpy as np

import commoditiesq as cq
from commoditiesq.models import FuturesPanel, SchwartzSmith

settles = cq.get(
    "futures_settlements", "eia", start="2021-01-01", end="2024-04-05", roots=["CL"], contracts=4
)
fit = SchwartzSmith.fit(FuturesPanel.from_settlements(settles, "CL"))
for name in ("kappa", "sigma_chi", "sigma_xi", "rho"):
    print(f"{name:10s} {fit.params[name]:7.3f} +- {fit.stderr[name]:.3f}")
print(f"short-term half-life: {365 * math.log(2) / fit.params['kappa']:.0f} days")
```

The last filtered state gives the model's curve; compare it with the market's:

```python
x = fit.filtered[-1]
months = np.array([1, 2, 3, 4])
model_curve = fit.model.forward(x, months / 12)
market_curve = cq.curve("CL", date(2024, 4, 5)).price
print(np.round(model_curve, 2), market_curve)
```

Under the model, an option on a futures contract is priced by simulating the factors:

```python
from commoditiesq.pricing import EuropeanOption, Market
from commoditiesq.pricing.engines import MonteCarlo

asof = date(2024, 4, 5)
option = EuropeanOption("CL", 85.0, date(2024, 6, 14), "call", futures_expiry=date(2024, 7, 22))
market = Market(asof=asof, rate=0.05, forwards={"CL": 85.2}, vols={"CL": 0.3})
price, se = MonteCarlo(n_paths=50_000, seed=1, model=fit.model, x0=x).price_with_error(option, market)
print(f"model price {price:.2f} +- {se:.2f}")
```
