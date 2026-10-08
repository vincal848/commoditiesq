"""Schwartz-Smith (2000) two-factor commodity model: ln S_t = chi_t + xi_t.

chi: short-term deviation, mean-reverting to 0 at speed kappa (OU).
xi:  long-term equilibrium level, Brownian motion with drift mu_xi.
The shocks are correlated with rho. Under the risk-neutral measure the
market prices of risk lam_chi and lam_xi shift the drifts:
    d chi = (-kappa chi - lam_chi) dt + sigma_chi dZ_chi
    d xi  = (mu_xi - lam_xi) dt       + sigma_xi  dZ_xi

Reference: Schwartz & Smith, "Short-Term Variations and Long-Term Dynamics
in Commodity Prices", Management Science 46(7), 2000.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class SchwartzSmith:
    kappa: float
    sigma_chi: float
    sigma_xi: float
    rho: float
    mu_xi: float
    lam_chi: float = 0.0
    lam_xi: float = 0.0

    def __post_init__(self):
        if self.kappa <= 0:
            raise ValueError("kappa must be > 0")
        if self.sigma_chi < 0 or self.sigma_xi < 0:
            raise ValueError("volatilities must be >= 0")
        if not -1 <= self.rho <= 1:
            raise ValueError("rho must be in [-1, 1]")

    def log_forward(self, chi0, xi0, T):
        """ln F(0, T): log futures price for maturities T (years)."""
        T = np.asarray(T, float)
        k, sc, sx, r = self.kappa, self.sigma_chi, self.sigma_xi, self.rho
        e = np.exp(-k * T)
        A = ((self.mu_xi - self.lam_xi) * T
             - (1 - e) * self.lam_chi / k
             + 0.5 * ((1 - np.exp(-2 * k * T)) * sc**2 / (2 * k)
                      + sx**2 * T
                      + 2 * (1 - e) * r * sc * sx / k))
        return e * chi0 + xi0 + A

    def forward(self, chi0, xi0, T):
        """F(0, T): futures curve for maturities T (years)."""
        return np.exp(self.log_forward(chi0, xi0, T))

    def _step(self, dt, risk_neutral):
        """Exact one-step transition constants (phi, m_chi, m_xi, l11, l21, l22)."""
        k, sc, sx, r = self.kappa, self.sigma_chi, self.sigma_xi, self.rho
        phi = math.exp(-k * dt)
        m_chi = -(self.lam_chi / k) * (1 - phi) if risk_neutral else 0.0
        m_xi = (self.mu_xi - self.lam_xi if risk_neutral else self.mu_xi) * dt
        v_chi = sc**2 * (1 - phi**2) / (2 * k)
        v_xi = sx**2 * dt
        cov = r * sc * sx * (1 - phi) / k
        # 2x2 Cholesky of the shock covariance
        l11 = math.sqrt(v_chi)
        l21 = cov / l11 if l11 > 0 else 0.0
        l22 = math.sqrt(max(v_xi - l21**2, 0.0))
        return phi, m_chi, m_xi, l11, l21, l22

    def simulate(self, chi0, xi0, T, n_steps, n_paths, rng=None, risk_neutral=True, engine="numpy"):
        """Spot paths on an even grid over [0, T], shape (n_paths, n_steps + 1).

        engine="c" runs the same recursion in src/cq.c (build it with make).
        rng: a seed or np.random.Generator.
        """
        rng = np.random.default_rng(rng)
        z = rng.standard_normal((2, n_paths, n_steps))
        consts = self._step(T / n_steps, risk_neutral)
        if engine == "c":
            from ._native import ss_log_paths
            log_s = ss_log_paths(z[0], z[1], chi0, xi0, *consts)
        elif engine == "numpy":
            log_s = _paths_numpy(z[0], z[1], chi0, xi0, *consts)
        else:
            raise ValueError(f"unknown engine {engine!r}")
        return np.exp(log_s)


def _paths_numpy(z1, z2, chi0, xi0, phi, m_chi, m_xi, l11, l21, l22):
    """Reference implementation of cq_ss_log_paths: vectorized over paths, loops over time."""
    n_paths, n_steps = z1.shape
    out = np.empty((n_paths, n_steps + 1))
    chi = np.full(n_paths, float(chi0))
    xi = np.full(n_paths, float(xi0))
    out[:, 0] = chi + xi
    for t in range(n_steps):
        chi = phi * chi + m_chi + l11 * z1[:, t]
        xi = xi + m_xi + l21 * z1[:, t] + l22 * z2[:, t]
        out[:, t + 1] = chi + xi
    return out
