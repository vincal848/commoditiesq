"""Merit-order supply stack: power prices from fuel prices, plant costs and load.

Each unit's marginal cost is heat_rate x fuel price + variable O&M + emission
rate x carbon price. Units are dispatched cheapest first; the price is the
cost of the unit that serves the last MW. Load above total capacity is unserved
and priced at the cap.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
DISPATCHABLE = ("gas", "oil", "coal")  # fuels whose units an availability factor derates


@dataclass(frozen=True)
class Unit:
    name: str
    capacity_mw: float
    heat_rate: float  # MMBtu/MWh
    fuel: str
    vom: float  # USD/MWh
    emission_rate: float = 0.0  # tCO2/MWh

    def __post_init__(self) -> None:
        if self.capacity_mw < 0:
            raise ValueError("capacity must be >= 0")
        if self.heat_rate < 0 or self.emission_rate < 0:
            raise ValueError("heat_rate and emission_rate must be >= 0")


@dataclass(frozen=True, eq=False)
class ClearResult:
    price: F64  # USD/MWh per hour
    marginal: npt.NDArray[np.str_]  # name of the price-setting unit ("" when load is unserved)
    unserved_mw: F64


class SupplyStack:
    def __init__(self, units: Sequence[Unit], price_cap: float = 1000.0) -> None:
        if not units:
            raise ValueError("a stack needs at least one unit")
        self.units = tuple(units)
        self.price_cap = price_cap
        self._names = np.array([u.name for u in self.units])
        self._capacity = np.array([u.capacity_mw for u in self.units], dtype=np.float64)

    def marginal_costs(
        self, fuel_prices: Mapping[str, float | F64], carbon_price: float | F64, n: int
    ) -> F64:
        """(n hours, n units) marginal cost matrix."""
        cost = np.empty((n, len(self.units)))
        carbon = np.broadcast_to(np.asarray(carbon_price, dtype=np.float64), (n,))
        for j, u in enumerate(self.units):
            if u.fuel not in fuel_prices:
                raise KeyError(f"no price for fuel {u.fuel!r}")
            fuel = np.broadcast_to(np.asarray(fuel_prices[u.fuel], dtype=np.float64), (n,))
            cost[:, j] = u.heat_rate * fuel + u.vom + u.emission_rate * carbon
        return cost

    def clear(
        self,
        load_mw: npt.ArrayLike,
        fuel_prices: Mapping[str, float | F64],
        carbon_price: float | F64 = 0.0,
    ) -> ClearResult:
        """Clear each hour's load. Fuel and carbon prices may be scalars or per-hour arrays."""
        load = np.atleast_1d(np.asarray(load_mw, dtype=np.float64))
        n = load.size
        cost = self.marginal_costs(fuel_prices, carbon_price, n)
        order = np.argsort(cost, axis=1, kind="stable")  # ties: the unit listed first runs first
        cumulative = np.cumsum(self._capacity[order], axis=1)
        position = (cumulative < load[:, None]).sum(
            axis=1
        )  # first unit whose cumulative capacity covers load
        served = position < len(self.units)
        pick = np.minimum(position, len(self.units) - 1)[:, None]
        unit = np.take_along_axis(order, pick, axis=1)[:, 0]
        price = np.where(served, np.take_along_axis(cost, unit[:, None], axis=1)[:, 0], self.price_cap)
        marginal = np.where(served, self._names[unit], "")
        unserved = np.maximum(load - self._capacity.sum(), 0.0)
        return ClearResult(price, marginal, unserved)


def _stack_price(
    units: Sequence[Unit],
    availability: float,
    imports_mw: float,
    load_mw: npt.ArrayLike,
    fuel_prices: Mapping[str, float | F64],
    carbon_price: float | F64,
) -> F64:
    scaled = [
        replace(u, capacity_mw=u.capacity_mw * availability) if u.fuel in DISPATCHABLE else u for u in units
    ]
    net = np.maximum(np.asarray(load_mw, dtype=np.float64) - imports_mw, 0.0)
    return SupplyStack(scaled).clear(net, fuel_prices, carbon_price).price


@dataclass(frozen=True)
class StackFit:
    """Calibrated stack: dispatchable capacity x availability, load net of flat imports, and a linear
    map from the stack's marginal cost to the market price (the spread a bid adds over cost)."""

    availability: float
    imports_mw: float
    slope: float
    intercept: float

    def predict(
        self,
        units: Sequence[Unit],
        load_mw: npt.ArrayLike,
        fuel_prices: Mapping[str, float | F64],
        carbon_price: float | F64 = 0.0,
    ) -> F64:
        cost = _stack_price(units, self.availability, self.imports_mw, load_mw, fuel_prices, carbon_price)
        return np.asarray(self.intercept + self.slope * cost, dtype=np.float64)


def calibrate_stack(
    units: Sequence[Unit],
    load_mw: npt.ArrayLike,
    price: npt.ArrayLike,
    fuel_prices: Mapping[str, float | F64],
    carbon_price: float | F64 = 0.0,
    availability: Sequence[float] = tuple(np.round(np.arange(0.6, 1.0001, 0.05), 2)),
    imports_mw: Sequence[float] = tuple(np.arange(0.0, 6001.0, 500.0)),
    allow_unserved: bool = False,
) -> StackFit:
    """Least squares over a grid of availability and imports, with slope and intercept by OLS at each.

    By default grid points that leave any training hour unserved are skipped, so the fitted
    availability, imports and slope keep their physical meaning. allow_unserved=True lets the price
    cap act as a scarcity indicator instead: on NYISO summer 2024 that forecasts better, but the
    slope collapses toward zero and the availability to the bottom of the grid.
    """
    y = np.asarray(price, dtype=np.float64)
    cap = SupplyStack(units).price_cap
    best: tuple[float, StackFit] | None = None
    for a in availability:
        for imp in imports_mw:
            x = _stack_price(units, a, imp, load_mw, fuel_prices, carbon_price)
            if not allow_unserved and (x >= cap).any():
                continue
            X = np.column_stack([np.ones_like(x), x])
            (b0, b1), *_ = np.linalg.lstsq(X, y, rcond=None)
            sse = float(np.sum((y - b0 - b1 * x) ** 2))
            if best is None or sse < best[0]:
                best = (sse, StackFit(float(a), float(imp), float(b1), float(b0)))
    if best is None:
        raise ValueError("every grid point leaves load unserved; widen the availability or imports grid")
    return best[1]
