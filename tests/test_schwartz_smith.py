"""Checks for the Schwartz-Smith model: `make test`, or `python tests/test_schwartz_smith.py`.

Plain asserts; also runs under pytest.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commoditiesq import SchwartzSmith  # noqa: E402

# WTI-ish: spot near $75, short-term shocks half-life ~5 months.
M = SchwartzSmith(kappa=1.5, sigma_chi=0.30, sigma_xi=0.15, rho=0.3,
                  mu_xi=0.02, lam_chi=0.05, lam_xi=0.01)
CHI0, XI0 = 0.05, np.log(72.0)


def test_forward_at_zero_maturity_is_spot():
    assert np.isclose(M.forward(CHI0, XI0, 0.0), np.exp(CHI0 + XI0))


def test_c_kernel_matches_numpy_reference():
    for rn in (True, False):
        a = M.simulate(CHI0, XI0, T=2.0, n_steps=37, n_paths=513, rng=1, risk_neutral=rn, engine="numpy")
        b = M.simulate(CHI0, XI0, T=2.0, n_steps=37, n_paths=513, rng=1, risk_neutral=rn, engine="c")
        assert np.allclose(a, b, rtol=1e-12, atol=0), np.abs(a - b).max()


def test_risk_neutral_spot_mean_reprices_futures_curve():
    # Under Q, E[S_t] = F(0, t) at every grid time: the simulator and the
    # closed-form curve have to agree, or one of them is wrong.
    T, n = 3.0, 30
    s = M.simulate(CHI0, XI0, T=T, n_steps=n, n_paths=100_000, rng=7, engine="c")
    t = np.linspace(0, T, n + 1)
    se = s.std(axis=0, ddof=1) / np.sqrt(s.shape[0])
    err = s.mean(axis=0) - M.forward(CHI0, XI0, t)
    assert np.all(np.abs(err[1:]) < 4 * se[1:]), (err / np.maximum(se, 1e-300)).round(2)


def test_bad_parameters_raise():
    for bad in (dict(kappa=0), dict(sigma_chi=-0.1), dict(rho=1.5)):
        kw = dict(kappa=1.0, sigma_chi=0.3, sigma_xi=0.1, rho=0.0, mu_xi=0.0) | bad
        try:
            SchwartzSmith(**kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
