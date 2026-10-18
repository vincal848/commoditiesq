"""Gaussian factor models: one implementation of simulation, forwards and Kalman fitting.

Every model here is linear Gaussian in its factors x:

    ln S_t = season(phase0 + t) + h . x_t
    x_{t+tau} | x_t  ~  N(M(tau) x_t + m(tau), V(tau))      (exact, any tau)

A model only supplies moments(tau, measure). From them:
- simulation is exact on any time grid;
- ln F(t, t + tau) = season + h . (M x_t + m^Q) + 1/2 h' V^Q h, affine in x_t,
  which is the Kalman measurement equation (Schwartz & Smith 2000);
- the P-measure moments over each gap between dates are the transition.
"""

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self

import numpy as np
import numpy.typing as npt

from .calibration import kalman_filter
from .fitting import FitResult, Transform, from_free, maximize, natural_params, to_free
from .panel import FuturesPanel

F64 = npt.NDArray[np.float64]
Measure = Literal["P", "Q"]
Moments = tuple[F64, F64, F64]  # M (..., k, k), m (..., k), V (..., k, k)


@dataclass(frozen=True, eq=False)
class Paths:
    """Simulated paths: factors (n_paths, n_times, k) and log spot (n_paths, n_times)."""

    times: F64
    factors: F64
    log_spot: F64

    @property
    def spot(self) -> F64:
        return np.exp(self.log_spot)


def check_times(times: npt.ArrayLike) -> F64:
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size < 2 or t[0] != 0.0:
        raise ValueError("times must be 1-D and start at 0")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing")
    return t


def psd_sqrt(V: F64) -> F64:
    """A matrix square root L with L L' = V for each (k, k) covariance, tolerant of singular V."""
    w, U = np.linalg.eigh(V)
    return np.asarray(U * np.sqrt(np.clip(w, 0.0, None))[..., None, :], dtype=np.float64)


class GaussianModel(ABC):
    """Base for frozen-dataclass models. Subclasses set n_factors, TRANSFORMS and moments()."""

    n_factors: ClassVar[int]
    # Estimated parameters and their unconstrained transforms; fields not listed are held fixed.
    TRANSFORMS: ClassVar[dict[str, Transform]]

    @abstractmethod
    def moments(self, tau: npt.ArrayLike, measure: Measure) -> Moments: ...

    @classmethod
    @abstractmethod
    def start(cls, panel: FuturesPanel) -> Self:
        """Starting values for fit(), informed by the data where that matters."""

    def loading(self) -> F64:
        return np.ones(self.n_factors)

    def season(self, phase: F64) -> F64:
        return np.zeros_like(phase)

    @property
    def phase0(self) -> float:
        """Calendar phase (fraction of the year) at t = 0; only seasonal models use it."""
        return 0.0

    # --- pricing and simulation -----------------------------------------------------------------

    def log_forward(self, x0: npt.ArrayLike, T: npt.ArrayLike) -> F64:
        """ln F(0, T) given today's factors x0."""
        x = np.asarray(x0, dtype=np.float64)
        tau = np.asarray(T, dtype=np.float64)
        M, m, V = self.moments(tau, "Q")
        h = self.loading()
        mean = np.einsum("...ij,...j->...i", M, x) + m
        return np.asarray(
            self.season(self.phase0 + tau) + mean @ h + 0.5 * np.einsum("i,...ij,j->...", h, V, h)
        )

    def forward(self, x0: npt.ArrayLike, T: npt.ArrayLike) -> F64:
        return np.exp(self.log_forward(x0, T))

    def forward_at(self, x_t: npt.ArrayLike, t: float, T: float) -> F64:
        """F(t, T): the futures price at model time t for delivery at T, given factors x_t.

        Same as forward(x_t, T - t) except that the seasonal term uses the
        delivery's calendar phase, phase0 + T, not phase0 + (T - t).
        """
        tau = T - t
        if tau < 0:
            raise ValueError("delivery T is before t")
        shift = self.season(np.asarray(self.phase0 + T)) - self.season(np.asarray(self.phase0 + tau))
        return np.asarray(self.forward(x_t, tau) * np.exp(shift))

    def simulate(
        self,
        x0: npt.ArrayLike,
        times: npt.ArrayLike,
        n_paths: int,
        seed: int | np.random.Generator | None = None,
        measure: Measure = "Q",
    ) -> Paths:
        """Exact simulation on `times` (years, starting at 0)."""
        t = check_times(times)
        k = self.n_factors
        rng = np.random.default_rng(seed)
        M, m, V = self.moments(np.diff(t), measure)
        L = psd_sqrt(V)
        factors = np.empty((n_paths, t.size, k))
        x = np.broadcast_to(np.asarray(x0, dtype=np.float64), (n_paths, k)).copy()
        factors[:, 0] = x
        for i in range(t.size - 1):
            z = rng.standard_normal((n_paths, k))
            x = x @ M[i].T + m[i] + z @ L[i].T
            factors[:, i + 1] = x
        log_spot = self.season(self.phase0 + t) + factors @ self.loading()
        return Paths(t, factors, log_spot)

    # --- calibration ----------------------------------------------------------------------------

    def _state_space(self, panel: FuturesPanel, measurement_std: F64) -> dict[str, F64]:
        h = self.loading()
        Mq, mq, Vq = self.moments(panel.tau, "Q")
        Z = np.einsum("j,tijk->tik", h, Mq)
        d = self.season(panel.phase) + mq @ h + 0.5 * np.einsum("j,tijk,k->ti", h, Vq, h)
        A, c, Q = self.moments(panel.dt, "P")
        y0 = panel.log_price[0]
        ok = np.isfinite(y0)
        x0 = np.linalg.lstsq(Z[0][ok], (y0 - d[0])[ok], rcond=None)[0]
        return {
            "y": np.asarray(panel.log_price),
            "Z": Z,
            "d": d,
            "A": A,
            "c": c,
            "Q": Q,
            "h": measurement_std**2,
            "x0": x0,
            "P0": np.eye(self.n_factors),
        }

    def loglik(self, panel: FuturesPanel, measurement_std: npt.ArrayLike) -> tuple[float, F64]:
        """Kalman log-likelihood of `panel` and the filtered factors (T, k)."""
        ss = self._state_space(panel, np.asarray(measurement_std, dtype=np.float64))
        return kalman_filter(**ss)

    @classmethod
    def fit(
        cls,
        panel: FuturesPanel,
        start: Self | None = None,
        fixed: Mapping[str, float] | None = None,
    ) -> FitResult[Self]:
        """Maximum likelihood by Kalman filter (Schwartz & Smith 2000), one measurement error per contract."""
        fixed = dict(fixed or {})
        names = [f.name for f in dataclasses.fields(cls)]  # type: ignore[arg-type]
        unknown = sorted(set(fixed) - set(names))
        if unknown:
            raise ValueError(f"unknown parameter(s) {unknown}; {cls.__name__} has {names}")
        begin = start if start is not None else cls.start(panel)
        base: dict[str, Any] = {**dataclasses.asdict(begin), **fixed}  # type: ignore[call-overload]
        if "phase0" in names and "phase0" not in fixed:
            # A fitted seasonal model is anchored at the panel's last date.
            base["phase0"] = float(panel.phase[-1, 0] - panel.tau[-1, 0]) % 1.0
        free = [n for n in names if n in cls.TRANSFORMS and n not in fixed]
        m = panel.log_price.shape[1]

        def build(theta: F64) -> tuple[Self, F64]:
            values = {n: from_free(float(v), cls.TRANSFORMS[n]) for n, v in zip(free, theta, strict=False)}
            model = cls(**{**base, **values})
            return model, np.exp(np.clip(theta[len(free) :], -30.0, 5.0))

        def ll(theta: F64) -> float:
            candidate: GaussianModel
            candidate, meas = build(theta)
            value: float = candidate.loglik(panel, meas)[0]
            return value

        theta0 = [to_free(float(base[n]), cls.TRANSFORMS[n]) for n in free] + [np.log(0.01)] * m
        est = maximize(ll, theta0)
        params, stderr = natural_params(names, cls.TRANSFORMS, fixed, base, est)
        model = cls(**params)
        meas = np.exp(est.theta[len(free) :])
        ss = model._state_space(panel, meas)
        loglik, filtered = kalman_filter(**ss)
        fitted = ss["d"] + np.einsum("tik,tk->ti", ss["Z"], filtered)
        return FitResult(
            model=model,
            params=params,
            stderr=stderr,
            loglik=loglik,
            n_obs=panel.n_obs,
            n_params=len(free) + m,
            converged=est.converged,
            message=est.message,
            measurement_std=meas,
            filtered=filtered,
            fitted_log_price=fitted,
        )
