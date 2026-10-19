"""Term-structure measures from futures settlements, point in time.

Every function takes a futures_settlements frame and returns one row per trade date with the
measure and its available_utc (the latest publication time of the settles it uses), so a
signal built on it can be aligned to what was known when.

Maturities are measured to the middle of each delivery period, in years (ACT/365) from the
trade date. Contract positions shift meaning through the year (the second contract is one
month out in early January and nearly two at the end), so the constant-tenor measures
interpolate in maturity instead.

roll_yield      annualized log slope between two contract positions: ln(F_near / F_far)
                / (tau_far - tau_near); positive in backwardation (the carry a long earns as
                the curve rolls down), as in Koijen, Moskowitz, Pedersen & Vrugt (2018),
                "Carry", Journal of Financial Economics 127(2), section 2 (commodities).
tenor_curve     log-price at constant maturities, interpolated linearly in maturity between
                contracts (no extrapolation: null beyond the listed curve).
curve_shape     slope and curvature from constant-tenor log prices.
rolled_returns  daily log returns of the contract a long holds, rolled roll_offset business
                days before expiry, always measured on one contract (no roll jumps).
"""

from collections.abc import Sequence

import numpy as np
import polars as pl

from ..core.schemas import validate
from .rolling import continuous_series

_YEAR = 365.0


def _with_maturity(frame: pl.DataFrame, root: str) -> pl.DataFrame:
    rows = validate(frame, "futures_settlements").filter(pl.col("root") == root)
    if rows.is_empty():
        raise ValueError(f"no {root} settlements")
    mid = pl.col("delivery_start") + (pl.col("delivery_end") - pl.col("delivery_start")) / 2
    return rows.with_columns(
        ((mid - pl.col("trade_date")).dt.total_days() / _YEAR).alias("tau"),
        pl.when(pl.col("settle") > 0).then(pl.col("settle").log()).alias("log_settle"),
        pl.col("delivery_start").rank("ordinal").over("trade_date").cast(pl.Int64).alias("position"),
    ).sort("trade_date", "delivery_start")


def roll_yield(frame: pl.DataFrame, root: str, near: int = 1, far: int = 2) -> pl.DataFrame:
    """trade_date, near, far (contract codes), roll_yield, available_utc.

    Null where either settle is not positive (a log slope through zero is meaningless)."""
    if not 1 <= near < far:
        raise ValueError("need 1 <= near < far")
    rows = _with_maturity(frame, root)
    a = rows.filter(pl.col("position") == near).select(
        "trade_date", pl.col("contract").alias("near"), pl.col("tau").alias("tau_n"),
        pl.col("log_settle").alias("x_n"), pl.col("available_utc").alias("a_n"),
    )  # fmt: skip
    b = rows.filter(pl.col("position") == far).select(
        "trade_date", pl.col("contract").alias("far"), pl.col("tau").alias("tau_f"),
        pl.col("log_settle").alias("x_f"), pl.col("available_utc").alias("a_f"),
    )  # fmt: skip
    return (
        a.join(b, on="trade_date", how="inner")
        .select(
            "trade_date",
            "near",
            "far",
            ((pl.col("x_n") - pl.col("x_f")) / (pl.col("tau_f") - pl.col("tau_n"))).alias("roll_yield"),
            pl.max_horizontal("a_n", "a_f").alias("available_utc"),
        )
        .sort("trade_date")
    )


def tenor_curve(
    frame: pl.DataFrame, root: str, tenors: Sequence[float] = (1 / 12, 0.25, 0.5, 1.0)
) -> pl.DataFrame:
    """trade_date, one log-price column per tenor (named "t0.083", "t0.25", ...), available_utc.

    Tenors are years to the middle of delivery. Linear interpolation of log price in maturity
    between the two contracts around each tenor; null outside the listed contracts."""
    if not tenors or any(t <= 0 for t in tenors):
        raise ValueError("tenors must be positive")
    rows = _with_maturity(frame, root).drop_nulls("log_settle")
    names = [f"t{t:.3g}" for t in tenors]
    out: dict[str, list[object]] = {"trade_date": [], **{n: [] for n in names}, "available_utc": []}
    for (day,), g in rows.group_by("trade_date", maintain_order=True):
        tau, x = g["tau"].to_numpy(), g["log_settle"].to_numpy()
        out["trade_date"].append(day)
        out["available_utc"].append(g["available_utc"].max())
        for n, t in zip(names, tenors, strict=True):
            inside = tau.size >= 2 and tau[0] <= t <= tau[-1]
            out[n].append(float(np.interp(t, tau, x)) if inside else None)
    schema: dict[str, pl.DataType] = {
        "trade_date": pl.Date(),
        **{n: pl.Float64() for n in names},
        "available_utc": pl.Datetime("us", "UTC"),
    }
    return pl.DataFrame(out, schema=schema).sort("trade_date")


def curve_shape(
    frame: pl.DataFrame, root: str, short: float = 1 / 12, mid: float = 0.25, long: float = 0.5
) -> pl.DataFrame:
    """trade_date, slope, curvature, available_utc from constant-tenor log prices.

    slope = (x_long - x_short) / (long - short), negative in backwardation;
    curvature = x_short - 2 x_mid + x_long for evenly spaced tenors, scaled to the spacing
    otherwise (the second difference over the tenors)."""
    if not 0 < short < mid < long:
        raise ValueError("need 0 < short < mid < long")
    c = tenor_curve(frame, root, (short, mid, long))
    s, m, lg = (f"t{t:.3g}" for t in (short, mid, long))
    w1, w2 = mid - short, long - mid
    second = 2 * ((pl.col(lg) - pl.col(m)) / w2 - (pl.col(m) - pl.col(s)) / w1) / (w1 + w2)
    return c.select(
        "trade_date",
        ((pl.col(lg) - pl.col(s)) / (long - short)).alias("slope"),
        (second * w1 * w2).alias("curvature"),
        "available_utc",
    )


def rolled_returns(frame: pl.DataFrame, root: str, roll_offset: int = 5) -> pl.DataFrame:
    """trade_date, contract (held), log_return, available_utc: the daily return of holding the
    nearest contract, rolled roll_offset business days before expiry. Each return is measured
    on one contract, so rolls never show up as price moves (the excess return of a long).
    Days around a non-positive settle (CL in April 2020) have no log return and are dropped."""
    cont = continuous_series(frame, root, adjust="ratio", roll_offset=roll_offset)
    stamps = (
        validate(frame, "futures_settlements")
        .filter(pl.col("root") == root)
        .group_by("trade_date")
        .agg(pl.col("available_utc").max())
    )
    return (
        cont.with_columns(
            pl.when(pl.col("adjusted") > 0).then(pl.col("adjusted").log()).diff().alias("log_return")
        )
        .drop_nulls("log_return")
        .join(stamps, on="trade_date", how="left")
        .select("trade_date", "contract", "log_return", "available_utc")
        .sort("trade_date")
    )
