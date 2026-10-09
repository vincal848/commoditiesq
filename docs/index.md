# CommoditiesQ

Energy commodities in Python with a C++ core: contract calendars and forward
curves, one `cq.get` over many data vendors (every row point-in-time via
`available_utc`), weather, fundamentals, stochastic curve models with Kalman
calibration, and pricing from Black-76 to least-squares Monte Carlo storage
and tolling.

```python
import commoditiesq as cq
from commoditiesq.models import FuturesPanel, SchwartzSmith

settles = cq.get(
    "futures_settlements", "eia", start="2015-01-01", end="2024-04-05", roots=["CL"], contracts=4
)
fit = SchwartzSmith.fit(FuturesPanel.from_settlements(settles, "CL"))
print(fit.params, fit.aic)
```

- [Examples](examples.md): five runnable scripts on live data, with their output.
- [Architecture](ARCHITECTURE.md): layers, abstractions, the C++ core.
- [Roadmap](ROADMAP.md): what's done and what's waiting on credentials.
