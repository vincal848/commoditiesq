"""Point-in-time backtesting: strategies see only what was public, and trade after they decide."""

from .engine import BacktestResult, PointInTime, max_drawdown, run
from .futures import FuturesCosts, FuturesResult, contracts_for, run_futures
from .signals import signal_returns, summary, vol_scaled

__all__ = [
    "BacktestResult",
    "FuturesCosts",
    "FuturesResult",
    "PointInTime",
    "contracts_for",
    "max_drawdown",
    "run",
    "run_futures",
    "signal_returns",
    "summary",
    "vol_scaled",
]
