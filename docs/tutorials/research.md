# Research a signal without fooling yourself

The package ships measurements and evaluation tools, not signals: the signal is yours. This
page takes an example idea (lean long when WTI is backwardated) through the tools, to show the
three things that most often go wrong: comparing the wrong contracts, trading on a price the
signal could not have known, and forgetting how many variants were tried.

```python
from datetime import date

import polars as pl

import commoditiesq as cq
from commoditiesq import evaluation as ev
from commoditiesq.backtest import signal_returns, summary, vol_scaled
from commoditiesq.curves import curve_shape, roll_yield, rolled_returns

settles = cq.get(
    "futures_settlements", "eia", start="2015-01-01", end="2024-04-05", roots=["CL"], contracts=4
)

carry = roll_yield(settles, "CL")  # annualized front-second slope, per trade date
shape = curve_shape(settles, "CL", 0.15, 0.25, 0.35)  # constant-tenor slope and curvature
returns = rolled_returns(settles, "CL")  # same-contract returns of a rolled long
print(carry.tail(3))
```

Each row carries `available_utc`, when every settle behind it was public. A signal from day
t's settle can first trade at day t+1's settle and first earns the return ending on day t+2,
so `signal_returns` defaults to `lag=2`:

```python
weights = carry.select(pl.col("trade_date").alias("date"), pl.col("roll_yield").sign().alias("CL"))
rets = returns.select(pl.col("trade_date").alias("date"), pl.col("log_return").alias("CL"))
sized = vol_scaled(weights, rets, target=0.10, window=63)  # uses only past returns
strategy = signal_returns(sized, rets, lag=2)
print(summary(strategy))
```

Does the signal predict, and for how long? And is the result more than the best of the
variants tried? Count every one: here three windows and two thresholds would be six.

```python
signal = weights.join(rets, on="date").sort("date")
print(ev.ic_decay(signal["CL"].to_numpy(), signal["CL_right"].to_numpy(), horizons=(1, 5, 21), lag=2))
print("turnover per day:", round(ev.turnover(sized.drop("date").fill_null(0).to_numpy()), 4))
print(
    "deflated Sharpe (6 variants tried):",
    round(ev.deflated_sharpe(strategy["return"].to_numpy(), n_trials=6), 3),
)
```

A deflated Sharpe ratio is the probability that the true Sharpe ratio beats the best one luck
would give over that many tries. Well below 0.95, as here, the backtest is consistent with
having picked a lucky variant, however good its Sharpe ratio looks.

For contract sizes, rolls, costs and margin, take the weights to `run_futures` (see the
backtest tutorial).
