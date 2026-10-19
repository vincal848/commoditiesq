"""Least-squares Monte Carlo (Longstaff & Schwartz 2001) for storage and swing contracts.

Spot follows a one-factor mean-reverting model fitted to today's curve:
    S_t = F(0, t) exp(X_t - Var(X_t) / 2),   dX = -kappa X dt + sigma dW,  X_0 = 0,
so E[S_t] = F(0, t) for every t. Both contracts are inventory problems on a
grid (Boogert & de Jong 2008): storage holds gas, a swing holds unused rights.
The backward induction runs in C++ (cpp/src/lsmc.cpp).
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from ...curves import ForwardCurve
from ...models.calibration import lsmc_inventory
from ..market import Market
from ..products import StorageContract, SwingContract, TollingAgreement
from .base import Engine

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]


def _ou_spot(F0: F64, times: F64, kappa: float, sigma: float, z: F64) -> F64:
    """S_t = F(0, t) exp(X_t - Var(X_t) / 2) with X an Ornstein-Uhlenbeck factor from 0, given normals z."""
    x = np.zeros(z.shape[0])
    out = np.empty_like(z)
    t_prev = 0.0
    for i, t in enumerate(times):
        dt = t - t_prev
        if dt > 0:
            sd = (
                sigma * math.sqrt(-math.expm1(-2 * kappa * dt) / (2 * kappa))
                if kappa > 0
                else sigma * math.sqrt(dt)
            )
            x = x * math.exp(-kappa * dt) + sd * z[:, i]
        var = sigma * sigma * -math.expm1(-2 * kappa * t) / (2 * kappa) if kappa > 0 else sigma * sigma * t
        out[:, i] = F0[i] * np.exp(x - 0.5 * var)
        t_prev = t
    return out


def _per_level(steps: I64, levels: int) -> I64:
    """(T,) limits for every level, or (T, levels) as given."""
    a = np.asarray(steps, dtype=np.int64)
    return np.ascontiguousarray(np.broadcast_to(a[:, None], (a.shape[0], levels)) if a.ndim == 1 else a)


def reachable(up: I64, down: I64, i0: int, final_lo: int, final_hi: int, levels: int) -> tuple[I64, I64]:
    """Levels reachable from i0 that can still reach [final_lo, final_hi].

    up and down are step limits per day, (T,), or per day and level, (T, levels) (ratchets).
    Index t is before day t; index T is after the last day.
    """
    up2, down2 = _per_level(up, levels), _per_level(down, levels)
    T = up2.shape[0]
    f_lo, f_hi = np.empty(T + 1, dtype=np.int64), np.empty(T + 1, dtype=np.int64)
    b_lo, b_hi = np.empty(T + 1, dtype=np.int64), np.empty(T + 1, dtype=np.int64)
    f_lo[0] = f_hi[0] = i0
    for t in range(T):
        idx = np.arange(f_lo[t], f_hi[t] + 1)
        f_lo[t + 1] = max(0, int((idx - down2[t, idx]).min()))
        f_hi[t + 1] = min(levels - 1, int((idx + up2[t, idx]).max()))
    b_lo[T], b_hi[T] = final_lo, final_hi
    level = np.arange(levels)
    for t in range(T - 1, -1, -1):
        ok = (level - down2[t] <= b_hi[t + 1]) & (level + up2[t] >= b_lo[t + 1])
        if not ok.any():
            raise ValueError("the final inventory is unreachable within the rate limits")
        first, last = int(level[ok][0]), int(level[ok][-1])
        if not ok[first : last + 1].all():
            raise ValueError(
                "the rate limits leave a gap in the levels that can reach the end; check ratchets"
            )
        b_lo[t], b_hi[t] = first, last
    lo, hi = np.maximum(f_lo, b_lo), np.minimum(f_hi, b_hi)
    if np.any(lo > hi):
        raise ValueError("the final inventory is unreachable within the rate limits")
    return lo, hi


@dataclass(frozen=True)
class _Problem:
    times: F64  # decision times in years from asof
    F0: F64
    df: F64
    v: F64
    up: I64  # (T, L) steps up from each level on each day
    down: I64  # (T, L)
    lo: I64
    hi: I64
    i0: int
    cost_in: float
    cost_out: float
    trade: float = 1.0
    pay: F64 | None = None
    buy: float = 1.0  # units bought per unit injected (1 / (1 - fuel))


@dataclass(frozen=True, eq=False)
class LSMC(Engine):
    kappa: float
    sigma: float
    n_paths: int = 10_000
    seed: int | None = 0
    levels: int = 51  # storage inventory grid
    degree: int = 3  # polynomial basis in S / F - 1
    ridge: float = 1e-10
    # Tolling: the fuel's own spot dynamics and its correlation with power (default: power's).
    fuel_kappa: float | None = None
    fuel_sigma: float | None = None
    rho: float = 0.0

    SUPPORTS = (StorageContract, SwingContract, TollingAgreement)

    def price(self, product: Any, market: Market) -> float:
        return self.price_with_error(product, market)[0]

    def price_with_error(self, product: Any, market: Market) -> tuple[float, float]:
        self._check(product)
        p = self._problem(product, market)
        if isinstance(product, TollingAgreement):
            S = self.spread_paths(product, market)
        else:
            S = self._spot_paths(p, np.random.default_rng(self.seed))
        pv = self._solve(p, S) * market.discount(p.times[0])
        return float(pv.mean()), float(pv.std(ddof=1) / math.sqrt(pv.size))

    def intrinsic(self, product: Any, market: Market) -> float:
        """Value of the best fixed plan against today's forward curve (no optionality)."""
        self._check(product)
        p = self._problem(product, market)
        return float(self._solve(p, p.F0[None, :])[0]) * market.discount(p.times[0])

    def intrinsic_plan(self, contract: StorageContract, market: Market) -> "StoragePlan":
        """The optimal schedule against today's curve (exact dynamic program on the same grid)."""
        return _intrinsic_plan(self, contract, market)

    def deltas(
        self,
        product: Any,
        market: Market,
        intrinsic: bool = False,
        rel_bump: float = 1e-2,
        workers: int | None = None,
    ) -> dict[str, float]:
        """Sensitivity of the value to each period of the underlying's forward curve, by
        central bump-and-reprice. LSMC reprices with the same seed (common random numbers).

        The bump is relative to each period's price. LSMC exercise decisions are
        discontinuous in the paths, so a tiny bump differences noise: at 1e-4 deltas
        exceed the facility's capacity. 1e-2 keeps them physical and stable across seeds.

        The revaluations run on `workers` threads (default: one per CPU); the C++
        kernel releases the GIL, so they run in parallel. Results do not depend on it.
        """
        self._check(product)
        return _deltas(self, product, market, intrinsic, rel_bump, workers)

    def _solve(self, p: _Problem, S: F64) -> F64:
        return lsmc_inventory(
            S, p.F0, p.df, p.v, p.up, p.down, p.lo, p.hi, p.i0,
            p.cost_in, p.cost_out, self.degree, self.ridge, p.trade, p.pay, p.buy,
        )  # fmt: skip

    def spread_paths(self, product: TollingAgreement, market: Market) -> F64:
        """Simulated daily spark spreads ($/MWh), (n_paths, n_days): power - heat_rate x fuel - vom,
        each leg a one-factor mean-reverting spot fitted to its curve, legs correlated by rho."""
        times, _ = self._timing(market, list(product.days))
        rng = np.random.default_rng(self.seed)
        z_power = rng.standard_normal((self.n_paths, times.size))
        z_fuel = self.rho * z_power + math.sqrt(1 - self.rho**2) * rng.standard_normal(
            (self.n_paths, times.size)
        )
        power = _ou_spot(
            np.array([market.forward(product.power, on=d) for d in product.days]),
            times,
            self.kappa,
            self.sigma,
            z_power,
        )
        fuel = _ou_spot(
            np.array([market.forward(product.fuel, on=d) for d in product.days]),
            times,
            self.kappa if self.fuel_kappa is None else self.fuel_kappa,
            self.sigma if self.fuel_sigma is None else self.fuel_sigma,
            z_fuel,
        )
        return np.asarray(power - product.heat_rate * fuel - product.vom, dtype=np.float64)

    def _spot_paths(self, p: _Problem, rng: np.random.Generator) -> F64:
        k, s = self.kappa, self.sigma
        t_prev, x = 0.0, np.zeros(self.n_paths)
        S = np.empty((self.n_paths, p.times.size))
        for i, t in enumerate(p.times):
            dt = t - t_prev
            if dt > 0:
                e = math.exp(-k * dt)
                sd = s * math.sqrt(-math.expm1(-2 * k * dt) / (2 * k)) if k > 0 else s * math.sqrt(dt)
                x = x * e + sd * rng.standard_normal(self.n_paths)
            var = s * s * -math.expm1(-2 * k * t) / (2 * k) if k > 0 else s * s * t
            S[:, i] = p.F0[i] * np.exp(x - 0.5 * var)
            t_prev = t
        return S

    def _problem(
        self, product: StorageContract | SwingContract | TollingAgreement, market: Market
    ) -> _Problem:
        if isinstance(product, TollingAgreement):
            return self._tolling(product, market)
        if isinstance(product, StorageContract):
            days = [product.start + timedelta(days=i) for i in range((product.end - product.start).days + 1)]
            return self._storage(product, market, days)
        return self._swing(product, market)

    @staticmethod
    def _timing(market: Market, days: list[date]) -> tuple[F64, F64]:
        times = np.array([market.t(d) for d in days])
        if times[0] < 0:
            raise ValueError("the contract must start on or after the valuation date")
        gaps = np.diff(times, append=times[-1] + 1 / 365)
        if market.discount_curve is None:
            return times, np.exp(-market.rate * gaps)
        # Discount from each decision to the next on the curve: D(t_{i+1}) / D(t_i).
        after = times + gaps
        df = np.array([market.discount(b) / market.discount(a) for a, b in zip(times, after, strict=True)])
        return times, df

    def _storage(self, c: StorageContract, market: Market, days: list[date]) -> _Problem:
        L = self.levels
        h = c.capacity / (L - 1)
        steps: dict[str, int] = {}
        for name in ("max_injection", "max_withdrawal", "initial_inventory", "final_inventory"):
            q = getattr(c, name) / h
            if abs(q - round(q)) > 1e-6:
                # Rounding would silently change the contract (a lower rate undervalues it).
                raise ValueError(
                    f"{name} = {getattr(c, name)} is not a multiple of the inventory grid spacing "
                    f"{h:g} (capacity / (levels - 1)); choose levels so that it is"
                )
            steps[name] = round(q)
        steps_up, steps_down = steps["max_injection"], steps["max_withdrawal"]
        if steps_up < 1 or steps_down < 1:
            raise ValueError(f"grid too coarse: spacing {h} exceeds a daily rate; use more levels")
        i0, final = steps["initial_inventory"], steps["final_inventory"]
        fill = np.arange(L) / (L - 1)  # inventory as a fraction of capacity, per level

        def ratcheted(top: int, ratchets: tuple[tuple[float, float], ...], name: str) -> I64:
            per_level = np.full(L, top, dtype=np.int64)
            for fraction, rate in ratchets:
                q = rate / h
                if abs(q - round(q)) > 1e-6:
                    raise ValueError(f"{name} rate {rate} is not a multiple of the grid spacing {h:g}")
                per_level[fill >= fraction - 1e-12] = round(q)
            return np.ascontiguousarray(np.broadcast_to(per_level, (len(days), L)))

        up = ratcheted(steps_up, c.injection_ratchets, "injection ratchet")
        down = ratcheted(steps_down, c.withdrawal_ratchets, "withdrawal ratchet")
        lo, hi = reachable(up, down, i0, final, final, L)
        times, df = self._timing(market, days)
        F0 = np.array([market.forward(c.underlying, on=d) for d in days])
        return _Problem(
            times,
            F0,
            df,
            np.arange(L, dtype=np.float64) * h,
            up,
            down,
            lo,
            hi,
            i0,
            c.injection_cost,
            c.withdrawal_cost,
            buy=1.0 / (1.0 - c.fuel),
        )

    def _tolling(self, c: TollingAgreement, market: Market) -> _Problem:
        T = len(c.days)
        up, down = _per_level(np.ones(T, dtype=np.int64), 2), _per_level(np.ones(T, dtype=np.int64), 2)
        start = 1 if c.initially_on else 0
        lo, hi = reachable(up, down, start, 0, 1, 2)
        times, df = self._timing(market, list(c.days))
        scale = np.array([abs(market.forward(c.power, on=d)) + 1.0 for d in c.days])  # regression normalizer
        # Level 0 is off, 1 is on: switching on pays the start cost, being on earns MWh x spread.
        return _Problem(
            times, scale, df, np.array([0.0, 1.0]), up, down, lo, hi, start, c.start_cost, 0.0,
            trade=0.0, pay=np.array([0.0, c.mwh_per_day]),
        )  # fmt: skip

    def _swing(self, c: SwingContract, market: Market) -> _Problem:
        K, T = c.max_exercises, len(c.exercise_dates)
        up = _per_level(np.zeros(T, dtype=np.int64), K + 1)
        down = _per_level(np.ones(T, dtype=np.int64), K + 1)
        lo, hi = reachable(up, down, K, 0, K - c.min_exercises, K + 1)
        times, df = self._timing(market, list(c.exercise_dates))
        F0 = np.array([market.forward(c.underlying, on=d) for d in c.exercise_dates])
        # Remaining rights x volume is the "inventory"; exercising one withdraws a volume at S - strike.
        grid = np.arange(K + 1, dtype=np.float64) * c.volume
        return _Problem(times, F0, df, grid, up, down, lo, hi, K, 0.0, c.strike)


@dataclass(frozen=True, eq=False)
class StoragePlan:
    """The optimal schedule against today's curve: inventory before each day and after the last (T + 1),
    the daily move (T; + injects, - withdraws), and the plan's present value. With fuel retained on
    injection, a day that injects dv buys dv / (1 - fuel)."""

    days: tuple[date, ...]
    inventory: F64
    injection: F64
    value: float
    fuel: float = 0.0

    @property
    def purchases(self) -> F64:
        """Units bought (+) or sold (-) each day: injections gross of fuel, withdrawals as they are."""
        return np.where(self.injection > 0, self.injection / (1.0 - self.fuel), self.injection)


def _intrinsic_plan(engine: "LSMC", contract: StorageContract, market: Market) -> StoragePlan:
    """Exact dynamic program on the forward curve, with a forward pass to recover the schedule."""
    days = [contract.start + timedelta(days=i) for i in range((contract.end - contract.start).days + 1)]
    p = engine._storage(contract, market, days)
    T, L = len(days), p.v.size
    value = np.zeros(L)
    choice = np.zeros((T, L), dtype=np.int64)
    for t in range(T - 1, -1, -1):
        new = np.full(L, -np.inf)
        price = p.F0[t]
        for i in range(int(p.lo[t]), int(p.hi[t]) + 1):
            for j in range(
                max(int(p.lo[t + 1]), i - int(p.down[t, i])), min(int(p.hi[t + 1]), i + int(p.up[t, i])) + 1
            ):
                dv = p.v[j] - p.v[i]
                cash = -dv * (price * p.buy + p.cost_in) if dv > 0 else -dv * (price - p.cost_out)
                total = cash + p.df[t] * value[j]
                if total > new[i]:
                    new[i], choice[t, i] = total, j
        value = new
    path = [p.i0]
    for t in range(T):
        path.append(int(choice[t, path[-1]]))
    inventory = p.v[np.array(path)]
    return StoragePlan(
        tuple(days),
        inventory,
        np.diff(inventory),
        float(value[p.i0]) * market.discount(p.times[0]),
        contract.fuel,
    )


def hedge(plan: StoragePlan, curve: ForwardCurve) -> pl.DataFrame:
    """The forward position per curve period that locks in the plan: long purchases (injections gross
    of fuel), short withdrawals."""
    day = np.array(plan.days, dtype="datetime64[D]")
    bought = plan.purchases
    position = [
        float(bought[(day >= start) & (day <= end)].sum())
        for start, end in zip(curve.delivery_start, curve.delivery_end, strict=True)
    ]
    return pl.DataFrame({"label": list(curve.labels), "position": position})


def _bumped(curve: ForwardCurve, index: int, h: float) -> ForwardCurve:
    price = curve.price.copy()
    price[index] += h
    return ForwardCurve(curve.asof, curve.labels, curve.delivery_start, curve.delivery_end, price, curve.unit)


def _deltas(
    engine: "LSMC",
    product: StorageContract | SwingContract,
    market: Market,
    intrinsic: bool,
    rel_bump: float,
    workers: int | None,
) -> dict[str, float]:
    if product.underlying not in market.curves:
        raise ValueError(f"deltas need a forward curve for {product.underlying!r} in market.curves")
    curve = market.curves[product.underlying]
    value = engine.intrinsic if intrinsic else engine.price  # same seed: common random numbers
    size = [rel_bump * (abs(float(p)) or 1.0) for p in curve.price]
    bumps = [(k, sign * size[k]) for k in range(len(curve.labels)) for sign in (1, -1)]

    def revalue(bump: tuple[int, float]) -> float:
        k, h = bump
        return value(
            product, replace(market, curves={**market.curves, product.underlying: _bumped(curve, k, h)})
        )

    with ThreadPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        values = list(pool.map(revalue, bumps))
    return {
        label: (values[2 * k] - values[2 * k + 1]) / (2 * bumps[2 * k][1])
        for k, label in enumerate(curve.labels)
    }
