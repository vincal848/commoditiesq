"""Mean-reverting jump diffusion for spiky prices (power, regional gas).

    dX = kappa (theta - X) dt + sigma dW + J dN,   X = ln S,
    N Poisson with rate jump_rate, J ~ N(jump_mean, jump_std^2).

Jumps decay at the same speed kappa as everything else, which is what turns
a jump into a spike. Under Q the diffusion's market price of risk `lam`
shifts the level to theta - lam sigma / kappa; jump risk is left unpriced
(the usual simplification, since spot power is not tradable to hedge it).
"""

import math
from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt

from .base import F64, Measure, Paths, check_times
from .fitting import FitResult, Transform, from_free, maximize, natural_params, to_free

TRANSFORMS: dict[str, Transform] = {
    "kappa": "pos",
    "theta": "real",
    "sigma": "pos",
    "jump_rate": "pos",
    "jump_mean": "real",
    "jump_std": "pos",
}
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)


@dataclass(frozen=True)
class MRJD:
    kappa: float
    theta: float
    sigma: float
    jump_rate: float
    jump_mean: float
    jump_std: float
    lam: float = 0.0

    n_factors = 1

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise ValueError("kappa must be > 0")
        if self.sigma < 0 or self.jump_std < 0:
            raise ValueError("sigma and jump_std must be >= 0")
        if self.jump_rate < 0:
            raise ValueError("jump_rate must be >= 0")

    def _level(self, measure: Measure) -> float:
        return self.theta if measure == "P" else self.theta - self.lam * self.sigma / self.kappa

    def log_forward(self, x0: npt.ArrayLike, T: npt.ArrayLike) -> F64:
        """ln E^Q[S_T]: the Gaussian part in closed form, the jump part by 64-point Gauss-Legendre."""
        x = float(np.asarray(x0, dtype=np.float64).reshape(-1)[0])
        t = np.asarray(T, dtype=np.float64)
        k = self.kappa
        e = np.exp(-k * t)
        gauss = e * x + (1 - e) * self._level("Q") + self.sigma**2 * -np.expm1(-2 * k * t) / (4 * k)
        # integral_0^T (E[exp(J e^{-k u})] - 1) du, nodes mapped from [-1, 1] to [0, T].
        u = (t[..., None] / 2) * (_NODES + 1)
        a = np.exp(-k * u)
        integrand = np.expm1(self.jump_mean * a + 0.5 * self.jump_std**2 * a * a)
        jumps = self.jump_rate * (t / 2) * (integrand @ _WEIGHTS)
        return np.asarray(gauss + jumps)

    def forward(self, x0: npt.ArrayLike, T: npt.ArrayLike) -> F64:
        return np.exp(self.log_forward(x0, T))

    def simulate(
        self,
        x0: npt.ArrayLike,
        times: npt.ArrayLike,
        n_paths: int,
        seed: int | np.random.Generator | None = None,
        measure: Measure = "Q",
    ) -> Paths:
        """Exact simulation: OU step in closed form, each jump decayed from its own arrival time."""
        t = check_times(times)
        rng = np.random.default_rng(seed)
        level, k = self._level(measure), self.kappa
        x = np.full(n_paths, float(np.asarray(x0, dtype=np.float64).reshape(-1)[0]))
        out = np.empty((n_paths, t.size))
        out[:, 0] = x
        for i, dt in enumerate(np.diff(t)):
            e = math.exp(-k * dt)
            sd = self.sigma * math.sqrt(-math.expm1(-2 * k * dt) / (2 * k))
            x = level + (x - level) * e + sd * rng.standard_normal(n_paths)
            n_jumps = rng.poisson(self.jump_rate * dt, n_paths)
            most = int(n_jumps.max(initial=0))
            if most:
                # Given N jumps in a step, arrival times are uniform; a jump at fraction
                # (1 - U) of the step has decayed by exp(-k dt U) at the step's end.
                U = rng.uniform(size=(n_paths, most))
                J = self.jump_mean + self.jump_std * rng.standard_normal((n_paths, most))
                live = np.arange(most) < n_jumps[:, None]
                x = x + (live * J * np.exp(-k * dt * U)).sum(axis=1)
            out[:, i + 1] = x
        return Paths(t, out[:, :, None], out)

    @classmethod
    def fit(cls, log_prices: npt.ArrayLike, dt: float) -> FitResult[Self]:
        """Maximum likelihood on an evenly spaced log price series (real-world measure).

        Transition density per step: a two-component normal mixture (no jump /
        one jump), the standard approximation for daily data. lam is not
        identified from spot prices and is held at 0.
        """
        x = np.asarray(log_prices, dtype=np.float64)
        prev, nxt = x[:-1], x[1:]
        names = list(TRANSFORMS)

        b, a = np.polyfit(prev, nxt, 1)
        b = min(max(b, 1e-3), 0.999)
        kappa0 = -math.log(b) / dt
        theta0 = a / (1 - b)
        resid_sd = float(np.std(nxt - (a + b * prev)))
        start = {
            "kappa": kappa0,
            "theta": theta0,
            "sigma": resid_sd * math.sqrt(2 * kappa0 / -math.expm1(-2 * kappa0 * dt)),
            "jump_rate": 5.0,
            "jump_mean": 0.0,
            "jump_std": 3 * resid_sd,
        }

        def ll(theta: F64) -> float:
            p = {n: from_free(float(v), TRANSFORMS[n]) for n, v in zip(names, theta, strict=True)}
            k = p["kappa"]
            e = math.exp(-k * dt)
            var = p["sigma"] ** 2 * -math.expm1(-2 * k * dt) / (2 * k)
            mean = p["theta"] + (prev - p["theta"]) * e
            q = -math.expm1(-p["jump_rate"] * dt)  # P(at least one jump in the step)
            var_j = var + p["jump_std"] ** 2
            no_jump = np.exp(-0.5 * (nxt - mean) ** 2 / var) / math.sqrt(2 * math.pi * var)
            jump = np.exp(-0.5 * (nxt - mean - p["jump_mean"]) ** 2 / var_j) / math.sqrt(2 * math.pi * var_j)
            return float(np.sum(np.log((1 - q) * no_jump + q * jump + 1e-300)))

        est = maximize(ll, [to_free(start[n], TRANSFORMS[n]) for n in names])
        params, stderr = natural_params([*names, "lam"], TRANSFORMS, {"lam": 0.0}, {}, est)
        return FitResult(
            model=cls(**params),
            params=params,
            stderr=stderr,
            loglik=est.loglik,
            n_obs=int(nxt.size),
            n_params=len(names),
            converged=est.converged,
            message=est.message,
        )
