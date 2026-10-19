"""ForwardCurve: an immutable strip of forward prices over delivery periods."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import cached_property
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from ..core.schemas import validate
from ..instruments.contract import Contract, quote_currency
from ..instruments.power import Block

FloatArray = npt.NDArray[np.float64]
DayArray = npt.NDArray[np.datetime64]
Dates = date | Sequence[date] | DayArray


@dataclass(frozen=True, eq=False)
class ForwardCurve:
    """Forward prices for non-overlapping delivery periods, sorted by start.

    Delivery periods are inclusive calendar-day ranges [start, end]. Arrays
    are made read-only, so a curve cannot change after construction.
    """

    asof: date
    labels: tuple[str, ...]
    delivery_start: DayArray
    delivery_end: DayArray
    price: FloatArray
    unit: str

    def __post_init__(self) -> None:
        start = np.asarray(self.delivery_start, dtype="datetime64[D]")
        end = np.asarray(self.delivery_end, dtype="datetime64[D]")
        price = np.asarray(self.price, dtype=np.float64)
        n = len(self.labels)
        if not (start.shape == end.shape == price.shape == (n,)) or n == 0:
            raise ValueError(
                "labels, delivery_start, delivery_end and price must be non-empty and equal length"
            )
        if np.any(end < start):
            raise ValueError("delivery_end before delivery_start")
        if np.any(start[1:] <= end[:-1]):
            raise ValueError("delivery periods must be sorted and non-overlapping")
        if not np.all(np.isfinite(price)):
            raise ValueError("prices must be finite")
        for name, arr in (("delivery_start", start), ("delivery_end", end), ("price", price)):
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)

    def in_currency(self, rate: float, currency: str) -> "ForwardCurve":
        """The curve in another currency: `rate` is units of `currency` per unit of the curve's
        currency (US dollars per pound for NBP to USD). Prices in cents or pence are scaled to
        the whole unit first, so NBP in GBp/therm at 1.27 USD/GBP comes out in USD/therm."""
        if not (rate > 0 and np.isfinite(rate)):
            raise ValueError("rate must be positive and finite")
        if "/" not in self.unit:
            raise ValueError(f"unit {self.unit!r} has no currency (expected e.g. 'USD/bbl')")
        scale = quote_currency(self.unit)[1]
        quantity = self.unit.split("/", 1)[1]
        return ForwardCurve(
            self.asof, self.labels, self.delivery_start, self.delivery_end,
            self.price * scale * rate, f"{currency}/{quantity}",
        )  # fmt: skip

    @classmethod
    def from_contracts(
        cls, asof: date, contracts: Sequence[Contract], prices: Sequence[float], unit: str
    ) -> "ForwardCurve":
        order = sorted(range(len(contracts)), key=lambda i: contracts[i].delivery_start)
        return cls(
            asof,
            tuple(contracts[i].code for i in order),
            np.array([contracts[i].delivery_start for i in order], dtype="datetime64[D]"),
            np.array([contracts[i].delivery_end for i in order], dtype="datetime64[D]"),
            np.array([prices[i] for i in order], dtype=np.float64),
            unit,
        )

    @classmethod
    def from_settlements(cls, frame: pl.DataFrame, root: str, trade_date: date) -> "ForwardCurve":
        """Build the `root` curve settled on `trade_date` from a futures_settlements frame."""
        rows = (
            validate(frame, "futures_settlements")
            .filter((pl.col("root") == root) & (pl.col("trade_date") == trade_date))
            .sort("delivery_start")
        )
        if rows.is_empty():
            raise ValueError(f"no {root} settlements on {trade_date}")
        units = rows["unit"].unique().to_list()
        if len(units) != 1:
            raise ValueError(f"mixed units in {root} settlements: {units}")
        return cls(
            trade_date,
            tuple(rows["contract"].to_list()),
            rows["delivery_start"].to_numpy().astype("datetime64[D]"),
            rows["delivery_end"].to_numpy().astype("datetime64[D]"),
            rows["settle"].to_numpy().astype(np.float64),
            units[0],
        )

    @cached_property
    def _smooth(self) -> tuple[DayArray, FloatArray]:
        from .smooth import smooth_daily

        return smooth_daily(self)

    def at(self, dates: Dates, method: Literal["flat", "linear", "smooth"] = "flat") -> FloatArray:
        """Forward price for delivery on each date.

        flat: the price of the period containing the date (NaN in gaps or
              outside the curve). Preserves every contract's price.
        linear: linear in time between period midpoints, flat out to the
                curve's first start and last end, NaN beyond. Smoother, but
                does not preserve contract averages.
        smooth: the maximum-smoothness daily curve that preserves every
                contract average (curves.smooth_daily); periods must be contiguous.
        """
        d = np.atleast_1d(np.asarray(dates, dtype="datetime64[D]"))
        inside = (d >= self.delivery_start[0]) & (d <= self.delivery_end[-1])
        if method == "flat":
            i = np.searchsorted(self.delivery_start, d, side="right") - 1
            i = np.clip(i, 0, len(self.price) - 1)
            covered = inside & (d >= self.delivery_start[i]) & (d <= self.delivery_end[i])
            return np.where(covered, self.price[i], np.nan)
        if method == "linear":
            mid = (
                self.delivery_start.astype(np.float64)
                + (self.delivery_end - self.delivery_start).astype(np.float64) / 2
            )
            out = np.interp(d.astype(np.float64), mid, self.price)
            return np.where(inside, out, np.nan)
        if method == "smooth":
            days, values = self._smooth
            i = np.clip((d - days[0]).astype(np.int64), 0, days.size - 1)
            return np.where(inside, values[i], np.nan)
        raise ValueError(f"unknown method {method!r}")

    def to_hourly(
        self, tz: str, block: Block | None = None, profile: npt.ArrayLike | None = None
    ) -> pl.DataFrame:
        """Shape each period's price into hourly prices (power).

        Hours are local to `tz`. With `block`, only that block's hours are
        returned, so a peak curve and an off-peak curve shape separately.
        `profile` is a (7, 24) array of relative weights by weekday (Mon=0)
        and hour ending - 1; hourly prices are price * weight / mean(weight)
        within each period, so every period's average equals its price.
        Returns columns ts_utc (interval start), label, price.
        """
        weights = np.ones((7, 24)) if profile is None else np.asarray(profile, dtype=np.float64)
        if weights.shape != (7, 24) or np.any(weights < 0):
            raise ValueError("profile must be a (7, 24) array of non-negative weights")

        frames = []
        for label, start, end, price in zip(
            self.labels, self.delivery_start, self.delivery_end, self.price, strict=True
        ):
            first = datetime.combine(start.astype(date), time())
            stop = datetime.combine(end.astype(date) + timedelta(days=1), time())
            local = pl.datetime_range(first, stop, "1h", closed="left", time_zone=tz, eager=True)
            if block is not None:
                local = local.filter(pl.Series(block.mask(local)))
            if local.is_empty():
                raise ValueError(f"{label}: no hours in block {block.name if block else ''}")
            w = weights[(local.dt.weekday() - 1).to_numpy(), local.dt.hour().to_numpy()]
            if w.mean() <= 0:
                raise ValueError(f"{label}: profile weights are zero over the period")
            frames.append(
                pl.DataFrame(
                    {
                        "ts_utc": local.dt.convert_time_zone("UTC"),
                        "label": label,
                        "price": float(price) * w / w.mean(),
                    }
                )
            )
        return pl.concat(frames)

    def spread(self, other: "ForwardCurve", ratio: float = 1.0) -> "ForwardCurve":
        """This curve minus ratio x `other`, over the delivery periods both curves quote.

        Periods are matched by delivery dates, not labels, so curves of different
        commodities combine (a crack: HO minus CL, labelled "HOH26-CLH26"). Both
        curves must be in the same unit and as of the same date; convert first
        (e.g. dataclasses.replace(curve, price=..., unit=...)) for a crack in $/bbl.
        """
        if self.unit != other.unit:
            raise ValueError(f"units differ ({self.unit} vs {other.unit}); convert one curve first")
        if self.asof != other.asof:
            raise ValueError(f"curves are as of different dates ({self.asof} vs {other.asof})")
        theirs = {
            (s, e): (lbl, p)
            for lbl, s, e, p in zip(
                other.labels, other.delivery_start, other.delivery_end, other.price, strict=True
            )
        }
        keep = [
            i
            for i, key in enumerate(zip(self.delivery_start, self.delivery_end, strict=True))
            if key in theirs
        ]
        if not keep:
            raise ValueError("spread needs curves with common delivery periods")
        pairs = [theirs[(self.delivery_start[i], self.delivery_end[i])] for i in keep]
        labels = tuple(
            mine if mine == lbl else f"{mine}-{lbl}"
            for mine, (lbl, _) in zip((self.labels[i] for i in keep), pairs, strict=True)
        )
        return ForwardCurve(
            self.asof,
            labels,
            self.delivery_start[keep],
            self.delivery_end[keep],
            self.price[keep] - ratio * np.array([p for _, p in pairs]),
            self.unit,
        )

    def roll(self, asof: date) -> "ForwardCurve":
        """The curve as of a later date: periods fully delivered by then are dropped."""
        keep = self.delivery_end >= np.datetime64(asof, "D")
        return ForwardCurve(
            asof,
            tuple(lbl for lbl, k in zip(self.labels, keep, strict=True) if k),
            self.delivery_start[keep],
            self.delivery_end[keep],
            self.price[keep],
            self.unit,
        )

    def to_arrow(self) -> Any:
        """The curve as a pyarrow Table (needs pyarrow, e.g. the [kdb] extra)."""
        return self.to_polars().to_arrow()

    def to_polars(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "label": list(self.labels),
                "delivery_start": self.delivery_start,
                "delivery_end": self.delivery_end,
                "price": self.price,
                "unit": self.unit,
                "asof": self.asof,
            }
        )
