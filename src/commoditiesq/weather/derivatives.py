"""Weather derivatives: degree-day and CAT indices, futures and options, burn analysis and a
daily temperature model with a closed-form expected index.

CME weather contracts (fact card; notice SER-9192, 2023): US cities pay $20 per index point of
the CME Degree Days Index, European cities EUR 20; the minimum price increment is one point.
The daily temperature is the average of the day's maximum and minimum, midnight to midnight;
HDD = max(base - T, 0) and CDD = max(T - base, 0) with base 65 F in the US and 18 C in Europe,
and CAT is the sum of daily average temperatures (C). Contracts are monthly, with seasonal
strips (HDD Nov-Mar and Dec-Feb, CDD May-Sep and Jul-Aug); US months stop trading on the second
exchange business day after the month, settled on the Speedwell index for the city.

Pricing:
- burn analysis: the payoff the contract would have had in each past year (optionally with
  the temperature trend moved to the contract's year), averaged and discounted;
- TemperatureModel: seasonal mean with a linear trend and a mean-reverting daily anomaly,
  X_{t+1} = phi X_t + sigma_month e (the discrete form of the Ornstein-Uhlenbeck model of
  Alaton, Djehiche & Stillberger 2002, "On modelling and pricing weather derivatives", Applied
  Mathematical Finance 9(1)). Each future day's temperature is normal given today's, so the
  expected HDD, CDD or CAT index is exact (the normal partial expectation day by day); options
  on the index are priced by simulation, which the closed form checks.

Days of the contract period up to `asof` count as observed; only the rest is modelled.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.stats import norm

F64 = npt.NDArray[np.float64]
IndexKind = Literal["HDD", "CDD", "CAT"]
CME_US_TICK = 20.0  # USD per index point
CME_EU_TICK = 20.0  # EUR per index point
_EPOCH = date(2000, 1, 1)
_YEAR_DAYS = 365.25


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=k) for k in range((end - start).days + 1)]


def _month_end(year: int, month: int) -> date:
    return (date(year + month // 12, month % 12 + 1, 1)) - timedelta(days=1)


@dataclass(frozen=True)
class WeatherIndex:
    """HDD, CDD or CAT summed over [start, end] (inclusive) at one location.

    base and unit: 65 F for US degree days, 18 C for European ones; CAT ignores the base."""

    kind: IndexKind
    start: date
    end: date
    base: float = 65.0
    unit: Literal["F", "C"] = "F"

    def __post_init__(self) -> None:
        if self.kind not in ("HDD", "CDD", "CAT"):
            raise ValueError("kind is HDD, CDD or CAT")
        if self.end < self.start:
            raise ValueError("end before start")

    @property
    def days(self) -> list[date]:
        return _days(self.start, self.end)

    def daily(self, temps: npt.ArrayLike) -> F64:
        """The day's index contribution from daily average temperatures."""
        t = np.asarray(temps, dtype=np.float64)
        if self.kind == "HDD":
            return np.maximum(self.base - t, 0.0)
        if self.kind == "CDD":
            return np.maximum(t - self.base, 0.0)
        return t

    def value(self, daily: pl.DataFrame, temp_col: str = "tavg", date_col: str = "date") -> float:
        """The index from a frame of daily average temperatures (one row per day, in `unit`).
        Every day of the period must be there: a missing day would understate the index."""
        rows = daily.filter(pl.col(date_col).is_between(self.start, self.end))
        missing = set(self.days) - set(rows[date_col].to_list())
        if missing:
            raise ValueError(
                f"{len(missing)} days of the index period have no temperature, e.g. {min(missing)}"
            )
        return float(self.daily(rows[temp_col].to_numpy()).sum())

    def shifted(self, year: int) -> "WeatherIndex":
        """The same calendar period in another year (the period's first year becomes `year`).
        A period ending on a month end still does (February keeps all its days), and Feb 29
        falls back to Feb 28 in a year without one."""
        dy = year - self.start.year

        def move(d: date, at_end: bool) -> date:
            y = d.year + dy
            if at_end and d == _month_end(d.year, d.month):
                return _month_end(y, d.month)
            return date(y, d.month, 28 if (d.month, d.day) == (2, 29) and not _leap(y) else d.day)

        return replace(self, start=move(self.start, False), end=move(self.end, True))


def _leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def monthly(
    kind: IndexKind, year: int, month: int, base: float = 65.0, unit: Literal["F", "C"] = "F"
) -> WeatherIndex:
    """A CME monthly contract's index period: the whole calendar month."""
    return WeatherIndex(kind, date(year, month, 1), _month_end(year, month), base, unit)


def strip(
    kind: IndexKind,
    first: tuple[int, int],
    last: tuple[int, int],
    base: float = 65.0,
    unit: Literal["F", "C"] = "F",
) -> WeatherIndex:
    """A seasonal strip from the first day of month `first` to the last of `last`, as
    (year, month): HDD Nov-Mar is strip("HDD", (2024, 11), (2025, 3))."""
    return WeatherIndex(kind, date(*first, 1), _month_end(*last), base, unit)


@dataclass(frozen=True)
class WeatherFuture:
    """Pays tick x index at the end of the period (USD 20 a point on CME US cities)."""

    index: WeatherIndex
    tick: float = CME_US_TICK

    def payoff(self, values: npt.ArrayLike) -> F64:
        return self.tick * np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class WeatherOption:
    """A call pays tick x max(index - strike, 0), a put tick x max(strike - index, 0); `cap`
    limits the payout (in money), as in most OTC degree-day options."""

    index: WeatherIndex
    strike: float
    kind: Literal["call", "put"] = "call"
    tick: float = CME_US_TICK
    cap: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("call", "put"):
            raise ValueError("kind is call or put")
        if self.cap is not None and self.cap <= 0:
            raise ValueError("cap must be positive")

    def payoff(self, values: npt.ArrayLike) -> F64:
        v = np.asarray(values, dtype=np.float64)
        intrinsic = v - self.strike if self.kind == "call" else self.strike - v
        pay = self.tick * np.maximum(intrinsic, 0.0)
        return np.minimum(pay, self.cap) if self.cap is not None else pay


Product = WeatherFuture | WeatherOption


# ---------------------------------------------------------------------------- burn analysis


def burn(
    product: Product,
    daily: pl.DataFrame,
    years: Sequence[int],
    detrend: bool = False,
    temp_col: str = "tavg",
    date_col: str = "date",
) -> pl.DataFrame:
    """year, index, payoff: the contract's period replayed in each past year.

    detrend=True first moves each day's temperature along a linear trend (fitted on `daily`)
    to the contract's own first year, so a warming record does not bias the index."""
    frame = daily.select(date_col, temp_col).sort(date_col)
    if detrend:
        t = _years_since_epoch(frame[date_col])
        slope = float(np.polyfit(t, frame[temp_col].to_numpy(), 1)[0])
        target = product.index.start.year
        frame = frame.with_columns(
            (pl.col(temp_col) + slope * (target - pl.col(date_col).dt.year())).alias(temp_col)
        )
    rows = []
    for y in years:
        idx = product.index.shifted(y)
        value = idx.value(frame, temp_col, date_col)
        rows.append({"year": y, "index": value, "payoff": float(product.payoff([value])[0])})
    return pl.DataFrame(rows, schema={"year": pl.Int64, "index": pl.Float64, "payoff": pl.Float64})


def burn_price(product: Product, daily: pl.DataFrame, years: Sequence[int], asof: date, rate: float = 0.0,
               detrend: bool = False, temp_col: str = "tavg", date_col: str = "date") -> float:  # fmt: skip
    """Mean burn payoff, discounted from the end of the period at `rate` (continuous)."""
    payoffs = burn(product, daily, years, detrend, temp_col, date_col)["payoff"].to_numpy()
    T = max((product.index.end - asof).days, 0) / 365.0
    return float(payoffs.mean() * math.exp(-rate * T))


# ---------------------------------------------------------------------------- temperature model


def _years_since_epoch(dates: pl.Series | Sequence[date]) -> F64:
    return np.array([(d - _EPOCH).days / _YEAR_DAYS for d in dates], dtype=np.float64)


@dataclass(frozen=True)
class TemperatureModel:
    """T = mean(t) + X, mean(t) = a + b t + c1 sin(2 pi t) + c2 cos(2 pi t) (t in years since
    2000), X_{t+1} = phi X_t + sigma[month of t+1] e, e standard normal."""

    a: float
    b: float
    c1: float
    c2: float
    phi: float
    sigma: tuple[float, ...]  # by month, January first

    def __post_init__(self) -> None:
        if not -1 < self.phi < 1:
            raise ValueError("phi must be in (-1, 1)")
        if len(self.sigma) != 12 or any(s <= 0 for s in self.sigma):
            raise ValueError("sigma needs 12 positive monthly values")

    def mean(self, days: Sequence[date]) -> F64:
        t = _years_since_epoch(days)
        w = 2 * math.pi * t
        return np.asarray(self.a + self.b * t + self.c1 * np.sin(w) + self.c2 * np.cos(w), dtype=np.float64)

    @classmethod
    def fit(cls, daily: pl.DataFrame, temp_col: str = "tavg", date_col: str = "date") -> "TemperatureModel":
        """Least squares for the seasonal mean and trend, then phi by least squares on
        consecutive days' anomalies and sigma per month from the innovations. Use only days
        known at the pricing date. Needs at least two years for a stable season and trend."""
        frame = daily.select(date_col, temp_col).drop_nulls().sort(date_col)
        days = frame[date_col].to_list()
        if len(days) < 730:
            raise ValueError("need at least two years of daily temperatures")
        T = frame[temp_col].to_numpy().astype(np.float64)
        t = _years_since_epoch(days)
        w = 2 * math.pi * t
        X = np.column_stack([np.ones_like(t), t, np.sin(w), np.cos(w)])
        coef, *_ = np.linalg.lstsq(X, T, rcond=None)
        x = T - X @ coef
        ordinal = np.array([d.toordinal() for d in days])
        next_day = np.diff(ordinal) == 1
        x0, x1 = x[:-1][next_day], x[1:][next_day]
        phi = float((x0 * x1).sum() / (x0 * x0).sum())
        resid = x1 - phi * x0
        months = np.array([d.month for d in days[1:]])[next_day]
        sigma = tuple(float(np.sqrt(np.mean(resid[months == m] ** 2))) for m in range(1, 13))
        a, b, c1, c2 = (float(c) for c in coef)
        return cls(a, b, c1, c2, phi, sigma)

    def _moments(self, asof: date, last_temp: float, days: Sequence[date]) -> tuple[F64, F64]:
        """Mean and standard deviation of each day's temperature given asof's (days after asof)."""
        x0 = last_temp - float(self.mean([asof])[0])
        h = np.array([(d - asof).days for d in days], dtype=np.float64)
        if np.any(h <= 0):
            raise ValueError("model days must be after asof")
        # Var X_{asof+h} = sum_{j=1..h} phi^{2(h-j)} sigma^2_{month(asof+j)}: one pass over days.
        horizon = int(h.max())
        var = np.empty(horizon)
        v = 0.0
        for j in range(1, horizon + 1):
            s = self.sigma[(asof + timedelta(days=j)).month - 1]
            v = self.phi * self.phi * v + s * s
            var[j - 1] = v
        hi = h.astype(int) - 1
        mu = self.mean(days) + self.phi**h * x0
        return np.asarray(mu, dtype=np.float64), np.sqrt(var[hi])

    def simulate(self, asof: date, last_temp: float, end: date, n: int, seed: int = 0) -> F64:
        """n paths of daily temperatures for the days after asof through end: (n, days)."""
        days = _days(asof + timedelta(days=1), end)
        rng = np.random.default_rng(seed)
        mean = self.mean(days)
        sig = np.array([self.sigma[d.month - 1] for d in days])
        x = np.full(n, last_temp - float(self.mean([asof])[0]))
        out = np.empty((n, len(days)))
        for k in range(len(days)):
            x = self.phi * x + sig[k] * rng.standard_normal(n)
            out[:, k] = mean[k] + x
        return out

    def _split(self, index: WeatherIndex, observed: pl.DataFrame, asof: date, temp_col: str,
               date_col: str) -> tuple[float, list[date], float]:  # fmt: skip
        """The index so far (days up to asof), the days still to come, and asof's temperature."""
        known = observed.filter(pl.col(date_col) <= asof)
        last = known.filter(pl.col(date_col) == asof)
        if last.is_empty():
            raise ValueError(f"no temperature on asof {asof}: the model starts from it")
        so_far = 0.0
        if index.start <= asof:
            so_far = replace(index, end=min(index.end, asof)).value(known, temp_col, date_col)
        future = [d for d in index.days if d > asof]
        return so_far, future, float(last[temp_col][0])

    def expected_index(self, index: WeatherIndex, observed: pl.DataFrame, asof: date,
                       temp_col: str = "tavg", date_col: str = "date") -> float:  # fmt: skip
        """E[index | temperatures up to asof], exact under the model."""
        so_far, future, last = self._split(index, observed, asof, temp_col, date_col)
        if not future:
            return so_far
        mu, s = self._moments(asof, last, future)
        if index.kind == "CAT":
            return so_far + float(mu.sum())
        gap = index.base - mu if index.kind == "HDD" else mu - index.base
        z = gap / s
        return so_far + float((gap * norm.cdf(z) + s * norm.pdf(z)).sum())

    def index_paths(self, index: WeatherIndex, observed: pl.DataFrame, asof: date, n: int = 20_000,
                    seed: int = 0, temp_col: str = "tavg", date_col: str = "date") -> F64:  # fmt: skip
        """n simulated values of the index given temperatures up to asof."""
        so_far, future, last = self._split(index, observed, asof, temp_col, date_col)
        if not future:
            return np.full(n, so_far)
        paths = self.simulate(asof, last, future[-1], n, seed)
        first = (future[0] - asof).days - 1
        return so_far + index.daily(paths[:, first:]).sum(axis=1)

    def price(self, product: Product, observed: pl.DataFrame, asof: date, rate: float = 0.0, n: int = 20_000,
              seed: int = 0, temp_col: str = "tavg", date_col: str = "date") -> float:  # fmt: skip
        """Discounted expected payoff: exact for a future, by simulation for an option."""
        T = max((product.index.end - asof).days, 0) / 365.0
        df = math.exp(-rate * T)
        if isinstance(product, WeatherFuture):
            return df * product.tick * self.expected_index(product.index, observed, asof, temp_col, date_col)
        values = self.index_paths(product.index, observed, asof, n, seed, temp_col, date_col)
        return df * float(product.payoff(values).mean())
