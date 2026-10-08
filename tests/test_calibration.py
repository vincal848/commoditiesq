"""Kalman-filter calibration of the Gaussian models to futures panels.

Goals:
- FuturesPanel turns a futures_settlements frame into dated log prices with
  each contract's time to expiry;
- maximum likelihood recovers known parameters from simulated panels, within
  4 reported standard errors;
- parameters can be held fixed (needed when fitting to spot prices, which
  carry no information about risk premia);
- on real data (EIA NYMEX contracts 1-4, 2015-2024) the fit is tight and
  beats the naive benchmark: Schwartz-Smith beats a random walk (GBM) and
  Schwartz 1F on CL by AIC; Lucia-Schwartz's seasonality beats plain
  Schwartz-Smith on NG, with the seasonal peak in winter;
- FitResult follows statsmodels: params, stderr, loglik, aic, bic, and a new
  calibrated model in .model.
"""

import dataclasses
import gzip
import math
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.core.schemas import FUTURES_SETTLEMENTS, validate
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.instruments import CL
from commoditiesq.models import (
    GBM,
    MRJD,
    FuturesPanel,
    GibsonSchwartz,
    LuciaSchwartz,
    Schwartz1F,
    SchwartzSmith,
)

FIXTURES = Path(__file__).parent / "fixtures"


@cache
def _eia_panel(root: str, start: date, end: date) -> FuturesPanel:
    raw = {
        f"{root}{n}": gzip.decompress((FIXTURES / f"eia_{FUTURES_SERIES[root][n - 1]}.xls.gz").read_bytes())
        for n in range(1, 5)
    }
    f = fetcher("futures_settlements", "eia")
    frame = validate(f.transform(raw, FuturesQuery(start, end, (root,), 4)), "futures_settlements")
    return FuturesPanel.from_settlements(frame, root)


# --- panel ---------------------------------------------------------------------------------------


def test_panel_from_settlements() -> None:
    p = _eia_panel("CL", date(2023, 1, 1), date(2023, 12, 31))
    T, m = p.log_price.shape
    assert m == 4
    assert T == len(p.dates) == 250  # NYMEX trading days in 2023
    assert np.all(p.tau >= 0)
    # tau hits exactly 0 only on a contract's last trading day.
    expiry_days = {CL.contract(2023, m).expiry for m in range(1, 13)} | {CL.contract(2024, 1).expiry}
    zero_days = {d.astype(date) for d in p.dates[p.tau[:, 0] == 0]}
    assert zero_days
    assert zero_days <= expiry_days
    assert np.all(np.diff(p.tau, axis=1) > 0)  # contract 2 expires after contract 1, etc.
    assert p.dt[0] == 0.0
    assert np.all(p.dt[1:] > 0)
    assert p.dt[1:].max() <= 5 / 365  # longest gap: a holiday weekend
    assert np.all(np.isfinite(p.log_price))


def test_panel_from_spot() -> None:
    dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(10)]
    p = FuturesPanel.from_spot(dates, np.linspace(3.0, 4.0, 10))
    assert p.log_price.shape == (10, 1)
    assert np.all(p.tau == 0.0)
    assert np.allclose(p.log_price[:, 0], np.log(np.linspace(3.0, 4.0, 10)))
    with pytest.raises(ValueError, match="positive"):
        FuturesPanel.from_spot(dates, np.linspace(-1.0, 4.0, 10))


# --- recovering known parameters -----------------------------------------------------------------


def _simulated_panel(model: SchwartzSmith, n_days: int, noise: float, seed: int) -> FuturesPanel:
    """Daily panel of 4 rolling monthly contracts generated from `model`."""
    rng = np.random.default_rng(seed)
    times = np.arange(n_days) / 365.0
    x = model.simulate(np.array([0.1, math.log(60.0)]), times, 1, seed=seed, measure="P").factors[0]
    dates = [date(2015, 1, 1) + timedelta(days=i) for i in range(n_days)]
    # Contract n expires (n months, minus elapsed part of the month) ahead.
    tau = np.array([[(30 * n - d.day + 1) / 365.0 for n in range(1, 5)] for d in dates])
    log_price = np.stack([model.log_forward(x[t], tau[t]) for t in range(n_days)])
    log_price += noise * rng.standard_normal(log_price.shape)
    return FuturesPanel(np.array(dates, dtype="datetime64[D]"), log_price, tau)


TRUE = SchwartzSmith(kappa=1.5, sigma_chi=0.30, sigma_xi=0.15, rho=0.3, mu_xi=0.02, lam_chi=0.05, lam_xi=0.01)


def test_recovers_schwartz_smith_parameters() -> None:
    res = SchwartzSmith.fit(_simulated_panel(TRUE, 1500, noise=0.002, seed=4))
    assert res.converged
    for name in ("kappa", "sigma_chi", "sigma_xi", "rho"):
        est, se, truth = res.params[name], res.stderr[name], getattr(TRUE, name)
        assert math.isfinite(se)
        assert se > 0
        assert abs(est - truth) < 4 * se, (name, est, truth, se)
    assert np.allclose(res.measurement_std, 0.002, rtol=0.3)


def test_fixed_parameters_stay_fixed_and_spot_fit_recovers_mean_reversion() -> None:
    truth = Schwartz1F(kappa=3.0, alpha=math.log(40.0), sigma=0.8, lam=0.0)
    times = np.arange(3000) / 365.0
    log_spot = truth.simulate(np.array([math.log(40.0)]), times, 1, seed=12, measure="P").log_spot[0]
    dates = [date(2010, 1, 1) + timedelta(days=i) for i in range(3000)]
    panel = FuturesPanel.from_spot(dates, np.exp(log_spot))
    res = Schwartz1F.fit(panel, fixed={"lam": 0.0})
    assert res.params["lam"] == 0.0
    assert math.isnan(res.stderr["lam"])
    for name in ("kappa", "alpha", "sigma"):
        assert abs(res.params[name] - getattr(truth, name)) < 4 * res.stderr[name], name


def test_recovers_mrjd_parameters_from_spot() -> None:
    truth = MRJD(kappa=25.0, theta=math.log(40.0), sigma=1.2, jump_rate=12.0, jump_mean=0.5, jump_std=0.25)
    times = np.arange(4000) / 365.0
    log_spot = truth.simulate(np.array([math.log(40.0)]), times, 1, seed=21, measure="P").log_spot[0]
    res = MRJD.fit(log_spot, dt=1 / 365.0)
    assert res.converged
    for name in ("kappa", "theta", "sigma", "jump_rate", "jump_mean"):
        est, se, true_value = res.params[name], res.stderr[name], getattr(truth, name)
        assert abs(est - true_value) < 4 * se, (name, est, true_value, se)


# --- real data -----------------------------------------------------------------------------------


def test_crude_oil_two_factor_beats_naive_benchmarks() -> None:
    panel = _eia_panel("CL", date(2015, 1, 1), date(2024, 4, 5))
    ss = SchwartzSmith.fit(panel)
    s1f = Schwartz1F.fit(panel)
    rw = GBM.fit(panel)
    assert ss.converged
    assert 0.05 < ss.params["kappa"] < 10.0
    # Filtered curve fits contracts 1-4 to within about a percent.
    resid = ss.fitted_log_price - panel.log_price
    assert np.sqrt(np.nanmean(resid**2)) < 0.02
    assert ss.aic < s1f.aic
    assert ss.aic < rw.aic


def test_gibson_schwartz_is_schwartz_smith_in_disguise() -> None:
    """Schwartz & Smith (2000) show the two models are equivalent: on the same
    panel their maximized log-likelihoods must agree (r is held fixed; it
    only enters through r - alpha)."""
    panel = _eia_panel("CL", date(2015, 1, 1), date(2024, 4, 5))
    ss = SchwartzSmith.fit(panel)
    gs = GibsonSchwartz.fit(panel, fixed={"r": 0.03})
    assert gs.converged
    assert gs.loglik == pytest.approx(ss.loglik, abs=2.0)
    assert gs.params["kappa"] == pytest.approx(ss.params["kappa"], rel=0.02)


def test_natural_gas_seasonality_pays_for_itself() -> None:
    panel = _eia_panel("NG", date(2015, 1, 1), date(2024, 4, 5))
    plain = SchwartzSmith.fit(panel)
    seasonal = LuciaSchwartz.fit(panel)
    assert seasonal.aic < plain.aic
    m = seasonal.model
    phases = np.linspace(0, 1, 365, endpoint=False)
    peak = phases[np.argmax(m.a1 * np.cos(2 * np.pi * phases) + m.b1 * np.sin(2 * np.pi * phases))]
    assert peak > 0.85 or peak < 0.17  # Nov-Feb: winter gas trades at a premium


# --- FitResult -----------------------------------------------------------------------------------


def test_fit_result_api() -> None:
    res = SchwartzSmith.fit(_simulated_panel(TRUE, 400, noise=0.003, seed=8))
    names = [f.name for f in dataclasses.fields(SchwartzSmith)]
    assert list(res.params) == names
    assert list(res.stderr) == names
    assert isinstance(res.model, SchwartzSmith)
    assert dataclasses.asdict(res.model) == res.params
    n_free = len(names) + res.measurement_std.size
    assert res.aic == pytest.approx(2 * n_free - 2 * res.loglik)
    assert res.bic == pytest.approx(n_free * math.log(res.n_obs) - 2 * res.loglik)
    assert res.n_obs == 400 * 4
    assert res.filtered.shape == (400, 2)
    assert res.fitted_log_price.shape == (400, 4)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.loglik = 0.0  # type: ignore[misc]


def test_start_values_and_unknown_fixed_names() -> None:
    panel = _simulated_panel(TRUE, 300, noise=0.003, seed=2)
    res = SchwartzSmith.fit(panel, start=TRUE)
    assert res.converged
    with pytest.raises(ValueError, match="unknown parameter"):
        SchwartzSmith.fit(panel, fixed={"nope": 1.0})


def test_empty_settlements_rejected() -> None:
    with pytest.raises(ValueError, match="no futures_settlements rows"):
        FuturesPanel.from_settlements(pl.DataFrame(schema=FUTURES_SETTLEMENTS), "CL")
