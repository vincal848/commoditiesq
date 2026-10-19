"""Battery storage: optimal arbitrage dispatch against a price path, by linear programming.

For prices p_t over intervals of dt hours, charge c_t and discharge d_t (MW, at most the power
rating) move the state of charge

    s_t = s_{t-1} + eta_c c_t dt - d_t dt / eta_d,    soc_min <= s_t <= soc_max,

and the battery earns sum_t [p_t (d_t - c_t) - cost d_t] dt, cost being a degradation charge
per MWh discharged. The problem is linear, so HiGHS (scipy.optimize.linprog) solves it exactly:
the value is the perfect-foresight intrinsic value of the price path, the upper bound any
dispatch policy can reach on it. `cycles` caps discharged energy at cycles x usable energy per
day, and `final_soc` pins the end state (default: back to the start, so days add up).

value_by_day optimizes each day separately from the same starting charge, the way a battery bid
into a day-ahead market is valued: the sum is below the whole-horizon optimum, which can carry
charge between days.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Battery:
    power_mw: float
    energy_mwh: float
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95  # round trip = product, about 90%
    soc_min: float = 0.0  # MWh
    soc_max: float | None = None  # MWh, default energy_mwh
    initial_soc: float = 0.0
    final_soc: float | None = None  # default: initial_soc
    degradation_cost: float = 0.0  # $/MWh discharged
    cycles_per_day: float | None = None  # cap on discharged energy / usable energy per day

    def __post_init__(self) -> None:
        if self.power_mw <= 0 or self.energy_mwh <= 0:
            raise ValueError("power and energy must be positive")
        if not (0 < self.charge_efficiency <= 1 and 0 < self.discharge_efficiency <= 1):
            raise ValueError("efficiencies must be in (0, 1]")
        top = self.top
        if not 0 <= self.soc_min <= self.initial_soc <= top:
            raise ValueError("need 0 <= soc_min <= initial_soc <= soc_max")

    @property
    def top(self) -> float:
        return self.energy_mwh if self.soc_max is None else self.soc_max

    @property
    def round_trip(self) -> float:
        return self.charge_efficiency * self.discharge_efficiency


@dataclass(frozen=True, eq=False)
class Dispatch:
    schedule: pl.DataFrame  # interval, price, charge_mw, discharge_mw, soc_mwh, revenue
    value: float


def dispatch(prices: npt.ArrayLike, battery: Battery, dt_hours: float = 1.0) -> Dispatch:
    """The revenue-maximizing schedule for `prices` ($/MWh per interval of dt_hours)."""
    p = np.asarray(prices, dtype=np.float64)
    n = p.size
    if n == 0 or not np.all(np.isfinite(p)):
        raise ValueError("prices must be a non-empty finite series")
    b = battery
    end = b.initial_soc if b.final_soc is None else b.final_soc
    if not b.soc_min <= end <= b.top:
        raise ValueError("final_soc outside the state-of-charge range")
    # Variables: c (n), d (n), s (n). Minimize -revenue.
    cost = np.concatenate([p * dt_hours, -(p - b.degradation_cost) * dt_hours, np.zeros(n)])
    A = lil_matrix((n + 1, 3 * n))
    rhs = np.zeros(n + 1)
    for t in range(n):
        # s_t - s_{t-1} - eta_c dt c_t + dt / eta_d d_t = 0
        A[t, 2 * n + t] = 1.0
        if t > 0:
            A[t, 2 * n + t - 1] = -1.0
        else:
            rhs[t] = b.initial_soc
        A[t, t] = -b.charge_efficiency * dt_hours
        A[t, n + t] = dt_hours / b.discharge_efficiency
    A[n, 3 * n - 1] = 1.0
    rhs[n] = end
    bounds = [(0, b.power_mw)] * (2 * n) + [(b.soc_min, b.top)] * n
    A_ub, b_ub = None, None
    if b.cycles_per_day is not None:
        days = n * dt_hours / 24.0
        A_ub = np.concatenate([np.zeros(n), np.full(n, dt_hours), np.zeros(n)])[None, :]
        b_ub = np.array([b.cycles_per_day * days * (b.top - b.soc_min)])
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A.tocsr(), b_eq=rhs, bounds=bounds, method="highs")
    if res.status != 0:
        raise ValueError(f"no feasible dispatch: {res.message}")
    c, d, s = res.x[:n], res.x[n : 2 * n], res.x[2 * n :]
    revenue = (p * (d - c) - b.degradation_cost * d) * dt_hours
    schedule = pl.DataFrame({"interval": np.arange(n), "price": p, "charge_mw": c, "discharge_mw": d,
                             "soc_mwh": s, "revenue": revenue})  # fmt: skip
    return Dispatch(schedule, float(revenue.sum()))


def value_by_day(prices: pl.DataFrame, battery: Battery, time_col: str = "ts", price_col: str = "price",
                 dt_hours: float = 1.0) -> pl.DataFrame:  # fmt: skip
    """date, value: each day's optimal dispatch on its own, starting and ending at the battery's
    initial charge. `prices` has local interval starts in `time_col`."""
    rows = []
    frame = prices.sort(time_col).with_columns(pl.col(time_col).dt.date().alias("_d"))
    for (day,), g in frame.group_by("_d", maintain_order=True):
        rows.append({"date": day, "value": dispatch(g[price_col].to_numpy(), battery, dt_hours).value})
    return pl.DataFrame(rows)
