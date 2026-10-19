"""Turn signals into strategy returns without looking ahead.

Inputs are wide frames: a date column and one column per asset. Returns are daily log returns
indexed by the day they END (rolled_returns gives them for one root). A weight on row t can
only earn returns that end after the trade it implies:

    a signal computed from day t's settlement is known after the settle (published around
    17:00 ET), so the earliest trade is day t+1's settle, and the first return it earns is
    the one ending on day t+2. That is lag=2, the default.

lag=1 assumes trading AT the settle the signal was computed from, which cannot be done; it is
the most common silent look-ahead in futures backtests. Use it only for signals known before
the settle (computed from the previous day, or intraday data timed before the close).

This is for quick research on daily weights. For contracts, costs, margin and rolls, use
run_futures.
"""

import math

import numpy as np
import polars as pl

TRADING_DAYS = 252


def _aligned(weights: pl.DataFrame, returns: pl.DataFrame, date_col: str) -> tuple[pl.DataFrame, list[str]]:
    assets = [c for c in weights.columns if c != date_col]
    missing = [a for a in assets if a not in returns.columns]
    if missing:
        raise ValueError(f"no returns for {missing}")
    w = weights.select(date_col, *(pl.col(a).alias(f"w_{a}") for a in assets))
    r = returns.select(date_col, *assets)
    return r.join(w, on=date_col, how="left").sort(date_col), assets


def signal_returns(
    weights: pl.DataFrame, returns: pl.DataFrame, lag: int = 2, date_col: str = "date"
) -> pl.DataFrame:
    """date, return (the portfolio's), and one contribution column per asset: weight from `lag`
    rows earlier times the asset's return. Missing weights count as flat; missing returns as 0.
    """
    if lag < 1:
        raise ValueError("lag must be >= 1: a weight cannot earn the return that ends on its own row")
    table, assets = _aligned(weights, returns, date_col)
    contrib = [
        (pl.col(f"w_{a}").shift(lag).fill_null(0.0) * pl.col(a).fill_null(0.0)).alias(a) for a in assets
    ]
    out = table.select(date_col, *contrib)
    return out.with_columns(pl.sum_horizontal(assets).alias("return")).select(date_col, "return", *assets)


def vol_scaled(
    weights: pl.DataFrame,
    returns: pl.DataFrame,
    target: float = 0.10,
    window: int = 63,
    date_col: str = "date",
) -> pl.DataFrame:
    """Weights rescaled per asset to `target` annualized volatility, using the realised vol of
    the `window` returns up to and including each row (known on that row, so no look-ahead).
    Null until `window` returns exist."""
    table, assets = _aligned(weights, returns, date_col)
    scaled = []
    for a in assets:
        vol = pl.col(a).rolling_std(window) * math.sqrt(TRADING_DAYS)
        scaled.append((pl.col(f"w_{a}") * target / vol).alias(a))
    return table.select(date_col, *scaled)


def summary(strategy: pl.DataFrame, periods_per_year: int = TRADING_DAYS) -> dict[str, float]:
    """Annualized return, volatility and Sharpe ratio, and max drawdown of a signal_returns frame."""
    r = strategy["return"].to_numpy()
    r = r[np.isfinite(r)]
    if r.size < 2:
        raise ValueError("need at least two returns")
    mean, sd = float(r.mean()), float(r.std(ddof=1))
    equity = np.cumsum(r)
    return {
        "annual_return": mean * periods_per_year,
        "annual_vol": sd * math.sqrt(periods_per_year),
        "sharpe": mean / sd * math.sqrt(periods_per_year) if sd > 0 else math.nan,
        "max_drawdown": float((np.maximum.accumulate(equity) - equity).max()),
    }
