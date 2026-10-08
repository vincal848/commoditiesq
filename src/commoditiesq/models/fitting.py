"""Maximum likelihood shared by every model: parameter transforms, optimizer, standard errors."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

F64 = npt.NDArray[np.float64]
Transform = Literal["pos", "corr", "prob", "real"]
PENALTY = 1e12  # objective for parameter values the model rejects


def to_free(value: float, transform: Transform) -> float:
    if transform == "pos":
        return math.log(value)
    if transform == "corr":
        return math.atanh(max(min(value, 0.999), -0.999))
    if transform == "prob":
        p = max(min(value, 1 - 1e-9), 1e-9)
        return math.log(p / (1 - p))
    return value


def from_free(theta: float, transform: Transform) -> float:
    if transform == "pos":
        return math.exp(min(theta, 50.0))
    if transform == "corr":
        return math.tanh(theta)
    if transform == "prob":
        return 1.0 / (1.0 + math.exp(-max(min(theta, 50.0), -50.0)))
    return theta


def _jacobian(value: float, transform: Transform) -> float:
    """d(natural)/d(free) at the estimate, for the delta method."""
    if transform == "pos":
        return value
    if transform == "corr":
        return 1.0 - value * value
    if transform == "prob":
        return value * (1.0 - value)
    return 1.0


@dataclass(frozen=True, eq=False)
class FitResult[M]:
    """Outcome of a maximum likelihood fit, statsmodels-style.

    params and stderr cover every model parameter in declaration order;
    fixed parameters have stderr NaN. measurement_std holds the per-contract
    measurement error of a Kalman fit (empty for spot-only fits).
    """

    model: M
    params: dict[str, float]
    stderr: dict[str, float]
    loglik: float
    n_obs: int
    n_params: int
    converged: bool
    message: str
    measurement_std: F64 = field(default_factory=lambda: np.empty(0))
    filtered: F64 = field(default_factory=lambda: np.empty((0, 0)))
    fitted_log_price: F64 = field(default_factory=lambda: np.empty((0, 0)))

    @property
    def aic(self) -> float:
        return 2 * self.n_params - 2 * self.loglik

    @property
    def bic(self) -> float:
        return self.n_params * math.log(self.n_obs) - 2 * self.loglik


@dataclass(frozen=True)
class Estimate:
    theta: F64  # free-scale optimum
    se_free: F64  # free-scale standard errors (NaN where the Hessian is not usable)
    loglik: float
    converged: bool
    message: str


def maximize(loglik: Callable[[F64], float], theta0: Sequence[float]) -> Estimate:
    """Maximize `loglik` over unconstrained parameters; standard errors from the numerical Hessian."""

    def objective(theta: F64) -> float:
        try:
            value = loglik(theta)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return PENALTY
        return -value if math.isfinite(value) else PENALTY

    start = np.asarray(theta0, dtype=np.float64)
    res = minimize(objective, start, method="L-BFGS-B")
    # A second pass from the first optimum: cheap insurance against early stops on flat ridges.
    res = minimize(objective, res.x, method="L-BFGS-B")
    theta = np.asarray(res.x, dtype=np.float64)
    hessian = _hessian(objective, theta)
    se = np.full(theta.size, np.nan)
    try:
        cov = np.linalg.inv(hessian)
        diag = np.diag(cov)
        ok = diag > 0
        se[ok] = np.sqrt(diag[ok])
    except np.linalg.LinAlgError:
        pass
    return Estimate(theta, se, -float(res.fun), bool(res.success), str(res.message))


def _hessian(f: Callable[[F64], float], x: F64) -> F64:
    n = x.size
    h = 1e-4 * np.maximum(1.0, np.abs(x))
    f0 = f(x)
    H = np.empty((n, n))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (
                4 * h[i] * h[j]
            )
    return H


def natural_params(
    names: Sequence[str],
    transforms: Mapping[str, Transform],
    fixed: Mapping[str, float],
    start: Mapping[str, Any],
    estimate: Estimate,
) -> tuple[dict[str, float], dict[str, float]]:
    """Map the free-scale estimate back to named parameters and delta-method standard errors."""
    params: dict[str, float] = {}
    stderr: dict[str, float] = {}
    i = 0
    for name in names:
        if name in fixed or name not in transforms:
            params[name] = float(fixed[name] if name in fixed else start[name])
            stderr[name] = math.nan
            continue
        value = from_free(float(estimate.theta[i]), transforms[name])
        params[name] = value
        stderr[name] = abs(_jacobian(value, transforms[name])) * float(estimate.se_free[i])
        i += 1
    return params, stderr
