"""Real options: valuing an operating asset with the flexibility to mothball, reopen or abandon.

A mine, refinery, smelter or peaking plant earns capacity x (price - variable cost) per period
while open, pays a maintenance cost while mothballed, pays a cost to close or to reopen, and can
be abandoned for its salvage value. Its value is more than the discounted margin of always
running: the right to stop when prices fall below cost is a strip of options, and switching
costs make it hold on through losses and wait through gains (hysteresis). Brennan & Schwartz
(1985), "Evaluating natural resource investments", Journal of Business 58(2); Dixit & Pindyck
(1994), Investment under Uncertainty, chapter 7.

The price follows a Cox-Ross-Rubinstein lattice with one step per period, drift r - delta
(delta the convenience yield, so the lattice's expectations match the futures curve's level
when delta is backed out of it). At the start of each period the operator picks the state
(paying any switching cost), then earns that state's cash flow; after the last period the
asset is worth its salvage value (0 by default).
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class OperatingAsset:
    capacity: float  # units produced per period while open
    variable_cost: float  # per unit
    fixed_cost_open: float = 0.0  # per period while open
    fixed_cost_closed: float = 0.0  # per period while mothballed (maintenance)
    close_cost: float = 0.0
    reopen_cost: float = 0.0
    salvage: float | None = None  # abandonment value; None: cannot abandon
    terminal_value: float = 0.0  # value after the last period


@dataclass(frozen=True, eq=False)
class AssetValue:
    open: float  # value if open today
    closed: float  # value if mothballed today
    close_below: F64  # per period: the price below which an open asset closes (nan: never)
    reopen_above: F64  # per period: the price above which a closed asset reopens (nan: never)


def value_operating_asset(
    asset: OperatingAsset,
    price: float,
    vol: float,
    rate: float,
    periods: int,
    dt: float = 1 / 12,
    convenience_yield: float = 0.0,
) -> AssetValue:
    """Value of the asset over `periods` periods of `dt` years on a CRR lattice."""
    if price <= 0 or vol <= 0 or periods < 1 or dt <= 0:
        raise ValueError("price, vol, periods and dt must be positive")
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    growth = math.exp((rate - convenience_yield) * dt)
    p = (growth - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("the lattice has no risk-neutral probability: shorten dt")
    disc = math.exp(-rate * dt)
    a = asset
    floor = -math.inf if a.salvage is None else a.salvage
    v_open = np.full(periods + 1, a.terminal_value)
    v_closed = np.full(periods + 1, a.terminal_value)
    close_below = np.full(periods, np.nan)
    reopen_above = np.full(periods, np.nan)
    for t in range(periods - 1, -1, -1):
        S = price * u ** (2 * np.arange(t + 1) - t)  # nodes at period t, lowest first
        cont_open = disc * (p * v_open[1 : t + 2] + (1 - p) * v_open[: t + 1])
        cont_closed = disc * (p * v_closed[1 : t + 2] + (1 - p) * v_closed[: t + 1])
        hold_open = a.capacity * (S - a.variable_cost) - a.fixed_cost_open + cont_open
        hold_closed = -a.fixed_cost_closed + cont_closed
        new_open = np.maximum.reduce([hold_open, hold_closed - a.close_cost, np.full_like(S, floor)])
        new_closed = np.maximum.reduce([hold_closed, hold_open - a.reopen_cost, np.full_like(S, floor)])
        closes = hold_closed - a.close_cost > hold_open
        reopens = hold_open - a.reopen_cost > hold_closed
        if closes.any():
            close_below[t] = S[closes].max()
        if reopens.any():
            reopen_above[t] = S[reopens].min()
        v_open, v_closed = new_open, new_closed
    return AssetValue(float(v_open[0]), float(v_closed[0]), close_below, reopen_above)
