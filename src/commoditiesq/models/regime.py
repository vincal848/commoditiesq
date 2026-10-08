"""Two-regime Markov-switching AR(1) for spiky prices (e.g. power), fitted with the Hamilton filter.

    x_t = c_s + phi_s x_{t-1} + sigma_s eps_t,   s_t in {0, 1} a Markov chain,
    P(stay in 0) = p00, P(stay in 1) = p11.

x is usually a log price. Regime 0 is the calm one (smaller sigma); fit()
relabels if the optimizer lands the other way round. References: Hamilton
(1989), Econometrica 57(2); Janczura & Weron (2010), Energy Economics 32(5).
"""

import math
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
import numpy.typing as npt

from .calibration import hamilton_filter
from .fitting import FitResult, Transform, from_free, maximize, natural_params, to_free

F64 = npt.NDArray[np.float64]
NAMES = ("c0", "phi0", "sigma0", "c1", "phi1", "sigma1", "p00", "p11")
TRANSFORMS: dict[str, Transform] = {
    "c0": "real",
    "phi0": "corr",
    "sigma0": "pos",
    "c1": "real",
    "phi1": "corr",
    "sigma1": "pos",
    "p00": "prob",
    "p11": "prob",
}


@dataclass(frozen=True)
class RegimeSwitching:
    c0: float
    phi0: float
    sigma0: float
    c1: float
    phi1: float
    sigma1: float
    p00: float
    p11: float

    def __post_init__(self) -> None:
        for name in ("p00", "p11"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be in (0, 1)")
        for name in ("phi0", "phi1"):
            if not -1 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be in (-1, 1) for a stationary regime")
        for name in ("sigma0", "sigma1"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")

    @property
    def transition(self) -> F64:
        return np.array([[self.p00, 1 - self.p00], [1 - self.p11, self.p11]])

    @property
    def stationary(self) -> F64:
        """Long-run share of time in each regime."""
        spike = (1 - self.p00) / (2 - self.p00 - self.p11)
        return np.array([1 - spike, spike])

    def simulate(
        self, x0: float, n_steps: int, n_paths: int, seed: int | np.random.Generator | None = None
    ) -> tuple[F64, npt.NDArray[np.int64]]:
        """Paths x and regimes, both (n_paths, n_steps + 1); the first regime is drawn as stationary."""
        rng = np.random.default_rng(seed)
        c = np.array([self.c0, self.c1])
        phi = np.array([self.phi0, self.phi1])
        sigma = np.array([self.sigma0, self.sigma1])
        stay = np.array([self.p00, self.p11])
        x = np.empty((n_paths, n_steps + 1))
        s = np.empty((n_paths, n_steps + 1), dtype=np.int64)
        x[:, 0] = x0
        s[:, 0] = (rng.uniform(size=n_paths) < self.stationary[1]).astype(np.int64)
        for t in range(1, n_steps + 1):
            prev = s[:, t - 1]
            switch = rng.uniform(size=n_paths) >= stay[prev]
            s[:, t] = np.where(switch, 1 - prev, prev)
            r = s[:, t]
            x[:, t] = c[r] + phi[r] * x[:, t - 1] + sigma[r] * rng.standard_normal(n_paths)
        return x, s

    def _logeta(self, x: F64) -> F64:
        prev, nxt = x[:-1], x[1:]
        out = np.empty((nxt.size, 2))
        for j, (c, phi, sigma) in enumerate(
            ((self.c0, self.phi0, self.sigma0), (self.c1, self.phi1, self.sigma1))
        ):
            z = (nxt - c - phi * prev) / sigma
            out[:, j] = -0.5 * z * z - math.log(sigma) - 0.5 * math.log(2 * math.pi)
        return out

    def loglik(self, x: npt.ArrayLike) -> tuple[float, F64]:
        """Log-likelihood of x[1:] given x[0], and filtered regime probabilities for x[1:]."""
        series = np.asarray(x, dtype=np.float64)
        return hamilton_filter(self._logeta(series), self.transition, self.stationary)

    @classmethod
    def _start(cls, x: F64) -> Self:
        phi, c = np.polyfit(x[:-1], x[1:], 1)
        phi = float(np.clip(phi, -0.95, 0.95))
        sd = float(np.std(x[1:] - (c + phi * x[:-1])))
        mean = float(np.mean(x))
        return cls(
            c0=float(c), phi0=phi, sigma0=0.7 * sd, c1=mean * 0.5, phi1=0.5, sigma1=3 * sd, p00=0.95, p11=0.7
        )

    @classmethod
    def fit(cls, x: npt.ArrayLike, start: Self | None = None) -> FitResult[Self]:
        """Maximum likelihood with the Hamilton filter; regime 0 is relabelled to be the calm one."""
        series = np.asarray(x, dtype=np.float64)
        begin = start if start is not None else cls._start(series)

        def ll(theta: F64) -> float:
            model = cls(**{n: from_free(float(v), TRANSFORMS[n]) for n, v in zip(NAMES, theta, strict=True)})
            return model.loglik(series)[0]

        est = maximize(ll, [to_free(getattr(begin, n), TRANSFORMS[n]) for n in NAMES])
        params, stderr = natural_params(NAMES, TRANSFORMS, {}, {}, est)
        model = cls(**params)
        if model.sigma0 > model.sigma1:
            swap = {"c0": "c1", "phi0": "phi1", "sigma0": "sigma1", "p00": "p11"}
            swap.update({v: k for k, v in swap.items()})
            params = {n: params[swap[n]] for n in NAMES}
            stderr = {n: stderr[swap[n]] for n in NAMES}
            model = replace(model, **params)
        loglik, filtered = model.loglik(series)
        return FitResult(
            model=model,
            params=params,
            stderr=stderr,
            loglik=loglik,
            n_obs=series.size - 1,
            n_params=len(NAMES),
            converged=est.converged,
            message=est.message,
            filtered=filtered,
        )
