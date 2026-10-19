"""Discount curves: zero rates by maturity, bootstrapped from US Treasury yields.

Treasury constant-maturity yields (FRED DGS1MO ... DGS30) are on a bond-equivalent basis:
bills (one year and under) as semiannually compounded yields, notes and bonds as par yields
of semiannual-coupon securities (U.S. Treasury, "Treasury Yield Curve Methodology").

The bootstrap: a bill yield y at maturity T gives D(T) = (1 + y / 2)^(-2T). Beyond one year,
par yields are interpolated linearly to every half year and each par bond is solved for its
final discount factor,

    1 = (c / 2) sum_{i < n} D(t_i) + (1 + c / 2) D(t_n),

so every input security reprices to par. Zero rates (continuously compounded) are interpolated
linearly in maturity and held flat beyond the first and last points (Hagan & West 2006,
"Interpolation Methods for Curve Construction", Applied Mathematical Finance 13(2), section 2).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]

# FRED constant-maturity series -> maturity in years
TREASURY_TENORS: dict[str, float] = {
    "cmt_1m": 1 / 12,
    "cmt_3m": 0.25,
    "cmt_6m": 0.5,
    "cmt_1y": 1.0,
    "cmt_2y": 2.0,
    "cmt_3y": 3.0,
    "cmt_5y": 5.0,
    "cmt_7y": 7.0,
    "cmt_10y": 10.0,
    "cmt_20y": 20.0,
    "cmt_30y": 30.0,
}


@dataclass(frozen=True, eq=False)
class DiscountCurve:
    """Continuously compounded zero rates at increasing maturities (years from asof)."""

    asof: date
    times: F64
    zero_rates: F64

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=np.float64)
        z = np.asarray(self.zero_rates, dtype=np.float64)
        if t.ndim != 1 or t.shape != z.shape or t.size == 0:
            raise ValueError("times and zero_rates must be non-empty and the same length")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("times must be positive and increasing")
        if not np.all(np.isfinite(z)):
            raise ValueError("zero rates must be finite")
        for name, arr in (("times", t), ("zero_rates", z)):
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)

    @classmethod
    def flat(cls, asof: date, rate: float) -> "DiscountCurve":
        return cls(asof, np.array([1.0]), np.array([rate]))

    def zero(self, T: float) -> float:
        """Zero rate to maturity T (years), continuously compounded."""
        return float(np.interp(max(T, 0.0), self.times, self.zero_rates))

    def discount(self, T: float) -> float:
        T = max(T, 0.0)
        return math.exp(-self.zero(T) * T)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Continuously compounded forward rate from t1 to t2."""
        if t2 <= t1:
            raise ValueError("t2 must be after t1")
        return math.log(self.discount(t1) / self.discount(t2)) / (t2 - t1)

    @classmethod
    def from_treasury(cls, asof: date, yields: Mapping[str, float]) -> "DiscountCurve":
        """Bootstrap from constant-maturity yields as decimals, keyed as TREASURY_TENORS
        ("cmt_3m": 0.0522, ...). Missing tenors are skipped; at least one is needed."""
        unknown = set(yields) - set(TREASURY_TENORS)
        if unknown:
            raise ValueError(f"unknown tenors {sorted(unknown)}; known: {list(TREASURY_TENORS)}")
        points = sorted((TREASURY_TENORS[k], float(v)) for k, v in yields.items())
        if not points:
            raise ValueError("no yields to bootstrap")
        bills = [(t, y) for t, y in points if t <= 1.0]
        bonds = [(t, y) for t, y in points if t > 1.0]
        times = [t for t, _ in bills]
        zeros = [2 * math.log1p(y / 2) for _, y in bills]  # D = (1 + y/2)^(-2t)
        if bonds:
            par_t = np.array([t for t, _ in points])
            par_y = np.array([y for _, y in points])

            def D(t: float) -> float:  # from what is solved so far
                return math.exp(-float(np.interp(t, times, zeros)) * t) if times else 1.0

            solved: dict[float, float] = {}
            for n in range(2, round(2 * bonds[-1][0]) + 1):
                tn = n / 2
                if tn <= 1.0:
                    continue
                c = float(np.interp(tn, par_t, par_y))  # par yield at tn
                annuity = sum(solved.get(i / 2, D(i / 2)) for i in range(1, n))
                dn = (1 - c / 2 * annuity) / (1 + c / 2)
                solved[tn] = dn
                times.append(tn)
                zeros.append(-math.log(dn) / tn)
        return cls(asof, np.array(times), np.array(zeros))
