"""Stochastic spot models.

Goals:
- forward curves equal the published closed forms (written out independently here);
- simulation is exact on any time grid: under Q the mean simulated spot
  reprices the forward curve at every time; under P factor moments match theory;
- seeds reproduce paths; models are immutable; bad parameters are rejected;
- MRJD (mean-reverting jump diffusion) jump contributions are simulated exactly,
  so its Monte Carlo mean matches the semi-closed-form forward.
"""

import dataclasses
import math

import numpy as np
import numpy.typing as npt
import pytest
from scipy.integrate import quad

from commoditiesq.models import GBM, MRJD, GibsonSchwartz, LuciaSchwartz, Schwartz1F, SchwartzSmith
from commoditiesq.models.base import GaussianModel

F64 = npt.NDArray[np.float64]
T_GRID = np.array([0.1, 0.5, 1.0, 2.0, 5.0])

SS = SchwartzSmith(kappa=1.5, sigma_chi=0.30, sigma_xi=0.15, rho=0.3, mu_xi=0.02, lam_chi=0.05, lam_xi=0.01)
SS_X0 = np.array([0.05, math.log(72.0)])
S1F = Schwartz1F(kappa=1.2, alpha=math.log(70.0), sigma=0.35, lam=0.1)
GBM_ = GBM(mu=0.06, sigma=0.3, mu_q=0.02)
LS = LuciaSchwartz(
    kappa=2.0,
    sigma_chi=0.4,
    sigma_xi=0.1,
    rho=0.2,
    mu_xi=0.0,
    lam_chi=0.0,
    lam_xi=0.0,
    a1=0.12,
    b1=-0.05,
    phase0=0.77,
)
GS = GibsonSchwartz(mu=0.08, kappa=1.2, alpha=0.06, sigma_s=0.35, sigma_d=0.25, rho=0.6, lam=0.02, r=0.04)
GS_X0 = np.array([math.log(70.0), 0.05])  # ln S, convenience yield
MR = MRJD(kappa=20.0, theta=math.log(40.0), sigma=1.0, jump_rate=10.0, jump_mean=0.3, jump_std=0.2, lam=0.5)


# --- closed forms, written independently of the implementation ---------------------------------


def ss_log_forward(m: SchwartzSmith, chi0: float, xi0: float, T: F64) -> F64:
    """Schwartz & Smith (2000), eq. (9)."""
    k, sc, sx, r = m.kappa, m.sigma_chi, m.sigma_xi, m.rho
    e = np.exp(-k * T)
    A = (
        (m.mu_xi - m.lam_xi) * T
        - (1 - e) * m.lam_chi / k
        + 0.5 * ((1 - np.exp(-2 * k * T)) * sc**2 / (2 * k) + sx**2 * T + 2 * (1 - e) * r * sc * sx / k)
    )
    return e * chi0 + xi0 + A


def s1f_log_forward(m: Schwartz1F, x0: float, T: F64) -> F64:
    """Schwartz (1997), model 1: ln F = e^{-kT} X + (1 - e^{-kT}) alpha* + sigma^2 (1 - e^{-2kT}) / (4k)."""
    alpha_star = m.alpha - m.lam / m.kappa
    e = np.exp(-m.kappa * T)
    return e * x0 + (1 - e) * alpha_star + m.sigma**2 * (1 - np.exp(-2 * m.kappa * T)) / (4 * m.kappa)


def gs_log_forward(m: GibsonSchwartz, x0: float, delta0: float, T: F64) -> F64:
    """Schwartz (1997), model 2, eq. (20)."""
    k, s1, s2, r = m.kappa, m.sigma_s, m.sigma_d, m.rho
    a_hat = m.alpha - m.lam / k
    e = np.exp(-k * T)
    A = (
        (m.r - a_hat + 0.5 * s2**2 / k**2 - s1 * s2 * r / k) * T
        + 0.25 * s2**2 * (1 - np.exp(-2 * k * T)) / k**3
        + (a_hat * k + s1 * s2 * r - s2**2 / k) * (1 - e) / k**2
    )
    return x0 - delta0 * (1 - e) / k + A


def mrjd_log_forward(m: MRJD, x0: float, T: float) -> float:
    """OU part in closed form; compound-Poisson part integrated with scipy.quad."""
    theta_q = m.theta - m.lam * m.sigma / m.kappa
    e = math.exp(-m.kappa * T)
    gauss = e * x0 + (1 - e) * theta_q + m.sigma**2 * (1 - math.exp(-2 * m.kappa * T)) / (4 * m.kappa)

    def mgf_minus_one(u: float) -> float:
        a = math.exp(-m.kappa * u)
        return math.exp(m.jump_mean * a + 0.5 * m.jump_std**2 * a * a) - 1.0

    jumps = m.jump_rate * float(quad(mgf_minus_one, 0.0, T)[0])
    return gauss + jumps


# --- forwards ------------------------------------------------------------------------------------


def test_schwartz_smith_forward_matches_closed_form() -> None:
    assert np.allclose(
        SS.log_forward(SS_X0, T_GRID), ss_log_forward(SS, SS_X0[0], SS_X0[1], T_GRID), rtol=0, atol=1e-12
    )


def test_schwartz_1f_forward_matches_closed_form() -> None:
    x0 = np.array([math.log(75.0)])
    assert np.allclose(S1F.log_forward(x0, T_GRID), s1f_log_forward(S1F, x0[0], T_GRID), rtol=0, atol=1e-12)


def test_gibson_schwartz_forward_matches_closed_form() -> None:
    assert np.allclose(
        GS.log_forward(GS_X0, T_GRID), gs_log_forward(GS, GS_X0[0], GS_X0[1], T_GRID), rtol=0, atol=1e-12
    )


def test_gbm_forward_is_cost_of_carry() -> None:
    x0 = np.array([math.log(3.0)])
    assert np.allclose(GBM_.forward(x0, T_GRID), 3.0 * np.exp(GBM_.mu_q * T_GRID), rtol=1e-14)


def test_lucia_schwartz_adds_the_seasonal_term() -> None:
    no_season = SchwartzSmith(**{f.name: getattr(LS, f.name) for f in dataclasses.fields(SchwartzSmith)})
    phase = LS.phase0 + T_GRID
    season = LS.a1 * np.cos(2 * np.pi * phase) + LS.b1 * np.sin(2 * np.pi * phase)
    expected = no_season.log_forward(SS_X0, T_GRID) + season
    assert np.allclose(LS.log_forward(SS_X0, T_GRID), expected, rtol=0, atol=1e-12)
    # Same calendar phase one year apart: same seasonal premium.
    one_year = LS.log_forward(SS_X0, np.array([3.0, 4.0])) - no_season.log_forward(
        SS_X0, np.array([3.0, 4.0])
    )
    assert one_year[0] == pytest.approx(one_year[1], abs=1e-12)


def test_mrjd_forward_matches_quadrature() -> None:
    x0 = np.array([math.log(55.0)])
    got = MR.log_forward(x0, T_GRID)
    expected = [mrjd_log_forward(MR, x0[0], float(t)) for t in T_GRID]
    assert np.allclose(got, expected, rtol=0, atol=1e-10)


def test_mrjd_without_jumps_is_schwartz_1f() -> None:
    no_jumps = dataclasses.replace(MR, jump_rate=0.0)
    as_1f = Schwartz1F(kappa=MR.kappa, alpha=MR.theta, sigma=MR.sigma, lam=MR.lam * MR.sigma)
    x0 = np.array([math.log(55.0)])
    assert np.allclose(no_jumps.log_forward(x0, T_GRID), as_1f.log_forward(x0, T_GRID), rtol=0, atol=1e-12)


def test_moments_are_vectorized() -> None:
    tau = np.linspace(0.0, 2.0, 15).reshape(5, 3)
    M, mean, V = SS.moments(tau, "Q")
    assert M.shape == (5, 3, 2, 2)
    assert mean.shape == (5, 3, 2)
    assert V.shape == (5, 3, 2, 2)
    assert np.allclose(V, np.swapaxes(V, -1, -2))  # covariances are symmetric
    M0, mean0, V0 = SS.moments(np.array(0.0), "P")
    assert np.allclose(M0, np.eye(2))
    assert np.allclose(mean0, 0.0)
    assert np.allclose(V0, 0.0)


# --- simulation ------------------------------------------------------------------------------------


def _mc_check(model: GaussianModel | MRJD, x0: F64, times: F64, n_paths: int = 100_000) -> None:
    paths = model.simulate(x0, times, n_paths, seed=7, measure="Q")
    s = paths.spot
    se = s.std(axis=0, ddof=1) / np.sqrt(n_paths)
    err = s.mean(axis=0) - model.forward(x0, times)
    assert np.all(np.abs(err[1:]) < 4 * se[1:]), np.round(err / np.maximum(se, 1e-300), 2)


@pytest.mark.parametrize(
    ("model", "x0"),
    [
        (GBM_, np.array([math.log(3.0)])),
        (S1F, np.array([math.log(75.0)])),
        (SS, SS_X0),
        (LS, SS_X0),
        (GS, GS_X0),
    ],
)
def test_risk_neutral_mean_reprices_the_forward_curve(model: GaussianModel, x0: F64) -> None:
    _mc_check(model, x0, np.linspace(0.0, 3.0, 13))


def test_mrjd_risk_neutral_mean_reprices_the_forward_curve() -> None:
    # Daily steps: jump decay within a step is simulated exactly, so no step-size bias.
    _mc_check(MR, np.array([math.log(55.0)]), np.linspace(0.0, 0.5, 26), n_paths=60_000)


def test_irregular_grid_is_exact() -> None:
    """One step to T and many uneven steps give the same distribution of log S_T."""
    T = 2.0
    one = SS.simulate(SS_X0, np.array([0.0, T]), 200_000, seed=1, measure="P").log_spot[:, -1]
    grid = np.sort(np.concatenate([[0.0, T], np.random.default_rng(3).uniform(0, T, 40)]))
    many = SS.simulate(SS_X0, grid, 200_000, seed=2, measure="P").log_spot[:, -1]
    assert one.mean() == pytest.approx(many.mean(), abs=4 * one.std() * np.sqrt(2 / 200_000))
    assert one.var() / many.var() == pytest.approx(1.0, abs=0.015)


def test_physical_factor_moments() -> None:
    T = 1.0
    f = SS.simulate(SS_X0, np.array([0.0, T]), 200_000, seed=5, measure="P").factors[:, -1, :]
    chi, xi = f[:, 0], f[:, 1]
    k = SS.kappa
    assert chi.mean() == pytest.approx(SS_X0[0] * math.exp(-k * T), abs=0.003)
    assert chi.var() == pytest.approx(SS.sigma_chi**2 * (1 - math.exp(-2 * k * T)) / (2 * k), rel=0.02)
    assert xi.mean() == pytest.approx(SS_X0[1] + SS.mu_xi * T, abs=0.003)
    corr = np.corrcoef(chi, xi)[0, 1]
    expected = SS.rho * SS.sigma_chi * SS.sigma_xi * (1 - math.exp(-k * T)) / k
    assert corr == pytest.approx(expected / math.sqrt(chi.var() * xi.var()), abs=0.01)


def test_mrjd_physical_mean_includes_jumps() -> None:
    T = 0.5
    x0 = math.log(55.0)
    x = MR.simulate(np.array([x0]), np.linspace(0, T, 31), 100_000, seed=9, measure="P").log_spot[:, -1]
    e = math.exp(-MR.kappa * T)
    expected = MR.theta + (x0 - MR.theta) * e + MR.jump_rate * MR.jump_mean * (1 - e) / MR.kappa
    assert x.mean() == pytest.approx(expected, abs=4 * x.std() / math.sqrt(100_000))


def test_paths_shape_and_seeds() -> None:
    times = np.linspace(0, 1, 5)
    p = SS.simulate(SS_X0, times, 10, seed=3)
    assert p.factors.shape == (10, 5, 2)
    assert p.log_spot.shape == (10, 5)
    assert np.array_equal(p.times, times)
    assert np.allclose(p.log_spot[:, 0], SS_X0.sum())
    assert np.array_equal(p.spot, np.exp(p.log_spot))
    assert np.array_equal(SS.simulate(SS_X0, times, 10, seed=3).log_spot, p.log_spot)
    assert not np.array_equal(SS.simulate(SS_X0, times, 10, seed=4).log_spot, p.log_spot)


def test_time_grid_must_start_at_zero_and_increase() -> None:
    with pytest.raises(ValueError, match="start at 0"):
        SS.simulate(SS_X0, np.array([0.5, 1.0]), 10)
    with pytest.raises(ValueError, match="increasing"):
        SS.simulate(SS_X0, np.array([0.0, 1.0, 1.0]), 10)


# --- parameters ----------------------------------------------------------------------------------


def test_models_are_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        SS.kappa = 2.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: dataclasses.replace(SS, kappa=0.0), "kappa"),
        (lambda: dataclasses.replace(SS, sigma_chi=-0.1), "volatilities"),
        (lambda: dataclasses.replace(SS, rho=1.2), "rho"),
        (lambda: dataclasses.replace(S1F, kappa=-1.0), "kappa"),
        (lambda: dataclasses.replace(GBM_, sigma=-0.2), "sigma"),
        (lambda: dataclasses.replace(MR, jump_rate=-1.0), "jump_rate"),
        (lambda: dataclasses.replace(MR, jump_std=-0.1), "jump_std"),
        (lambda: dataclasses.replace(GS, kappa=0.0), "kappa"),
        (lambda: dataclasses.replace(GS, rho=-1.5), "rho"),
    ],
)
def test_bad_parameters_rejected(build: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build()  # type: ignore[operator]
