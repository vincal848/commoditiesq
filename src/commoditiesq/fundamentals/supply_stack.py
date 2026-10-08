"""Merit-order supply stack: power prices from fuel prices, plant costs and load.

Each unit's marginal cost is heat_rate x fuel price + variable O&M + emission
rate x carbon price. Units are dispatched cheapest first; the price is the
cost of the unit that serves the last MW. Load above total capacity is unserved
and priced at the cap.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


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
