"""Forecast evaluation: point and probabilistic scores, comparison tests, walk-forward splits.

Every forecast in the library is judged the same way: score it out of sample
(walk_forward_splits), compare it with a naive benchmark (diebold_mariano), and
for intervals or VaR check the coverage (interval_coverage, kupiec).
"""

import math
from collections.abc import Iterator, Sequence
from datetime import timedelta
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

F64 = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


def _f(x: npt.ArrayLike) -> F64:
    return np.asarray(x, dtype=np.float64)


def mae(actual: npt.ArrayLike, predicted: npt.ArrayLike) -> float:
    return float(np.mean(np.abs(_f(actual) - _f(predicted))))


def rmse(actual: npt.ArrayLike, predicted: npt.ArrayLike) -> float:
    return float(np.sqrt(np.mean((_f(actual) - _f(predicted)) ** 2)))


def mase(actual: npt.ArrayLike, predicted: npt.ArrayLike, train: npt.ArrayLike, m: int = 1) -> float:
    """MAE scaled by the in-sample MAE of the (seasonal, lag m) naive forecast (Hyndman & Koehler 2006).

    Below 1 beats naive persistence on the training data's own terms. Defined at and below zero prices,
    unlike MAPE.
    """
    t = _f(train)
    return mae(actual, predicted) / float(np.mean(np.abs(t[m:] - t[:-m])))


def pinball(actual: npt.ArrayLike, quantile_forecast: npt.ArrayLike, q: float) -> float:
    """Mean quantile (pinball) loss of a q-quantile forecast."""
    u = _f(actual) - _f(quantile_forecast)
    return float(np.mean(np.maximum(q * u, (q - 1) * u)))


def crps_normal(actual: npt.ArrayLike, mu: npt.ArrayLike, sigma: npt.ArrayLike) -> float:
    """Mean CRPS of normal forecasts, closed form (Gneiting & Raftery 2007)."""
    s = _f(sigma)
    z = (_f(actual) - _f(mu)) / s
    per_obs = s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))
    return float(np.mean(per_obs))


def crps_ensemble(actual: npt.ArrayLike, samples: npt.ArrayLike) -> float:
    """Mean CRPS of simulated forecasts: samples has one row of draws per observation.

    E|X - y| - E|X - X'| / 2, with the second term from the sorted draws in O(m log m).
    """
    x = np.sort(_f(samples), axis=1)
    y = _f(actual)[:, None]
    m = x.shape[1]
    weights = 2 * np.arange(1, m + 1) - m - 1
    spread = 2 * (x @ weights) / m**2  # E|X - X'|
    return float(np.mean(np.mean(np.abs(x - y), axis=1) - spread / 2))


def diebold_mariano(
    e1: npt.ArrayLike,
    e2: npt.ArrayLike,
    h: int = 1,
    loss: Literal["squared", "absolute", "identity"] = "squared",
) -> tuple[float, float]:
    """Equal-accuracy test of two forecasts' errors (Diebold & Mariano 1995), with the Harvey, Leybourne
    and Newbold (1997) small-sample correction and Student-t reference.

    Returns (statistic, two-sided p-value). Negative statistics mean forecast 1 is more accurate. h is
    the forecast horizon: h-step errors overlap, so h - 1 autocovariances enter the variance. At h = 1
    this is exactly the paired t-test on the loss differential.
    """
    a, b = _f(e1), _f(e2)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"e1 and e2 must be 1-d and the same length: {a.shape} vs {b.shape}")
    if loss == "squared":
        d = a**2 - b**2
    elif loss == "absolute":
        d = np.abs(a) - np.abs(b)
    else:
        d = a - b
    n = d.size
    dc = d - d.mean()
    gamma = [float(dc[k:] @ dc[: n - k]) / n for k in range(h)]
    if gamma[0] == 0:  # constant differential: identical forecasts, or one always worse by the same amount
        mean = float(d.mean())
        return (0.0, 1.0) if mean == 0 else (math.copysign(math.inf, mean), 0.0)
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:  # the truncated long-run variance can go negative; fall back to the lag-0 term
        var = gamma[0] / n
    dm = float(d.mean()) / math.sqrt(var)
    stat = dm * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, float(2 * stats.t.sf(abs(stat), n - 1))


def mincer_zarnowitz(
    actual: npt.ArrayLike,
    predicted: npt.ArrayLike,
    cov: Literal["hac", "iid"] = "hac",
    lags: int | None = None,
) -> tuple[float, float, float]:
    """Regress actual on predicted: (intercept, slope, p-value of the joint test of 0 and 1).

    An unbiased, efficient forecast has intercept 0 and slope 1; a slope below 1 means the forecast
    moves too much (Mincer & Zarnowitz 1969).

    Forecast errors are usually autocorrelated (overlapping horizons, persistent misses), so by
    default the test uses the Newey & West (1987) HAC covariance with Bartlett weights
    1 - j / (lags + 1). Without `lags`, the bandwidth is Andrews' (1991) AR(1) plug-in for the
    Bartlett kernel (eq. 6.4 with section 6 weights): S_T = 1.1447 (alpha n)^(1/3), from AR(1)
    fits to each score column. The Wald statistic over 2 is referred to F(2, n - 2).

    cov="iid" gives the classical F test from the restricted and unrestricted sums of squares,
    valid only for independent, homoskedastic errors.
    """
    y, f = _f(actual), _f(predicted)
    if y.shape != f.shape:
        raise ValueError(f"actual and predicted differ in length: {y.size} vs {f.size}")
    n = y.size
    X = np.column_stack([np.ones(n), f])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    if cov == "iid":
        ssr_u = float(u @ u)
        ssr_r = float(np.sum((y - f) ** 2))
        F = ((ssr_r - ssr_u) / 2) / (ssr_u / (n - 2))
    else:
        g = X * u[:, None]  # score contributions
        L = _andrews_bartlett_lags(g) if lags is None else lags
        if L < 0:
            raise ValueError("lags must be >= 0")
        S = g.T @ g
        for j in range(1, min(L, n - 1) + 1):
            G = g[j:].T @ g[:-j]
            S += (1 - j / (L + 1)) * (G + G.T)
        XtX_inv = np.linalg.inv(X.T @ X)
        V = XtX_inv @ S @ XtX_inv
        r = beta - np.array([0.0, 1.0])
        F = float(r @ np.linalg.solve(V, r)) / 2
    return float(beta[0]), float(beta[1]), float(stats.f.sf(F, 2, n - 2))


def _andrews_bartlett_lags(g: F64) -> int:
    """Andrews (1991) AR(1) plug-in bandwidth for the Bartlett kernel, as a whole number of lags."""
    n = int(g.shape[0])
    num = den = 0.0
    for col in g.T:
        x, z = col[1:], col[:-1]
        rho = float(np.clip((z @ x) / (z @ z), -0.97, 0.97)) if z @ z > 0 else 0.0
        s2 = float(np.mean((x - rho * z) ** 2))
        num += 4 * rho**2 * s2**2 / ((1 - rho) ** 6 * (1 + rho) ** 2)
        den += s2**2 / (1 - rho) ** 4
    alpha = num / den if den > 0 else 0.0
    return min(math.floor(1.1447 * math.pow(alpha * n, 1 / 3)), n - 1)


def kupiec(breaches: int, n: int, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures test: (likelihood ratio, p-value) for `breaches`
    exceedances in `n` observations of an interval or VaR at confidence alpha. Small p-values reject."""
    p, x = 1 - alpha, breaches

    def loglik(q: float) -> float:
        # Binomial log-likelihood without the constant, with 0 * log 0 = 0.
        misses = (n - x) * math.log1p(-q) if n - x else 0.0
        hits = x * math.log(q) if x else 0.0
        return misses + hits

    lr = max(-2.0 * (loglik(p) - loglik(x / n)), 0.0)
    return lr, float(stats.chi2.sf(lr, df=1))


def interval_coverage(
    actual: npt.ArrayLike, lower: npt.ArrayLike, upper: npt.ArrayLike, level: float
) -> tuple[float, float, float]:
    """Empirical coverage of [lower, upper] intervals and the Kupiec test of it: (rate, LR, p-value)."""
    y = _f(actual)
    inside = (y >= _f(lower)) & (y <= _f(upper))
    lr, p = kupiec(int((~inside).sum()), y.size, level)
    return float(inside.mean()), lr, p


def walk_forward_splits(
    times: Sequence[Any] | npt.NDArray[Any], boundaries: Sequence[Any], embargo: timedelta = timedelta(0)
) -> Iterator[tuple[Mask, Mask]]:
    """Expanding-window splits: (train, test) boolean masks over `times`, one per boundary.

    Test block k is boundaries[k] <= t < boundaries[k + 1] (the last runs to the end). Training uses
    only t < boundaries[k] - embargo; set embargo to the target's horizon or publication lag so a
    training label never overlaps the test period.
    """
    t = np.asarray(times)
    edges = list(boundaries)
    for k, start in enumerate(edges):
        test = t >= start
        if k + 1 < len(edges):
            test &= t < edges[k + 1]
        yield t < start - embargo, test


# --- signal research --------------------------------------------------------------------------------

EULER_GAMMA = 0.5772156649015329


def information_coefficient(
    signal: npt.ArrayLike, forward_returns: npt.ArrayLike, method: Literal["spearman", "pearson"] = "spearman"
) -> float:
    """Correlation between a signal and the returns that follow it (pairs with a NaN dropped).
    Spearman (rank) by default, which a few large returns cannot dominate."""
    x, y = _f(signal), _f(forward_returns)
    if x.shape != y.shape:
        raise ValueError(f"signal and returns differ in length: {x.size} vs {y.size}")
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return math.nan
    x, y = x[ok], y[ok]
    if method == "spearman":
        x, y = stats.rankdata(x), stats.rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def ic_decay(
    signal: npt.ArrayLike, returns: npt.ArrayLike, horizons: Sequence[int] = (1, 5, 10, 21), lag: int = 1
) -> dict[int, float]:
    """IC of the signal at t against the summed returns of t+lag .. t+lag+h-1, per horizon h.

    returns[t] is the return ending at t. lag is how many rows after the signal the first
    return it can earn ends (see backtest.signal_returns for why settle-based signals need 2)."""
    x, r = _f(signal), _f(returns)
    if x.shape != r.shape:
        raise ValueError("signal and returns must be the same length")
    out = {}
    for h in horizons:
        if h < 1:
            raise ValueError("horizons must be >= 1")
        csum = np.concatenate([[0.0], np.nancumsum(r)])
        fwd = np.full(x.size, np.nan)
        for t in range(x.size):
            a, b = t + lag, t + lag + h
            if b <= x.size:
                fwd[t] = csum[b] - csum[a]
        out[h] = information_coefficient(x, fwd)
    return out


def turnover(weights: npt.ArrayLike) -> float:
    """Average one-way turnover per period: mean over periods of sum |w_t - w_{t-1}| / 2
    (rows are periods, columns assets; a 1-D input is one asset)."""
    w = _f(weights)
    w = w[:, None] if w.ndim == 1 else w
    if w.shape[0] < 2:
        return 0.0
    return float(np.mean(np.nansum(np.abs(np.diff(w, axis=0)), axis=1)) / 2)


def probabilistic_sharpe(returns: npt.ArrayLike, benchmark: float = 0.0) -> float:
    """Probability that the true per-period Sharpe ratio exceeds `benchmark`, given the sample's
    length, skewness and kurtosis (Bailey & Lopez de Prado 2012, "The Sharpe Ratio Efficient
    Frontier", Journal of Risk 15(2)):

        PSR = Phi((SR - SR*) sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1) / 4 SR^2))
    """
    r = _f(returns)
    r = r[np.isfinite(r)]
    T = r.size
    if T < 3 or r.std(ddof=1) == 0:
        return math.nan
    sr = float(r.mean() / r.std(ddof=1))
    g3 = float(stats.skew(r))
    g4 = float(stats.kurtosis(r, fisher=False))
    denom = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - benchmark) * math.sqrt(T - 1) / denom))


def deflated_sharpe(
    returns: npt.ArrayLike, n_trials: int, trial_sharpes: npt.ArrayLike | None = None
) -> float:
    """Probabilistic Sharpe ratio against the best Sharpe ratio expected from `n_trials` tries
    with no skill (Bailey & Lopez de Prado 2014, "The Deflated Sharpe Ratio", Journal of
    Portfolio Management 40(5)):

        SR* = sqrt(V) ((1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e))),  g = Euler's constant

    V is the variance of the per-period Sharpe ratios across the trials (`trial_sharpes`); if
    not given, the variance of a Sharpe estimate under no skill, 1 / (T - 1). Count every
    variation you tried (parameters, universes, signals), not only the ones you kept.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    r = _f(returns)
    T = int(np.isfinite(r).sum())
    if n_trials == 1:
        return probabilistic_sharpe(r, 0.0)
    # Variance of the trials' Sharpe ratios; without them, a no-skill estimate's: 1 / (T - 1).
    V = float(np.var(_f(trial_sharpes), ddof=1)) if trial_sharpes is not None else 1.0 / max(T - 1, 1)
    N = n_trials
    sr_star = math.sqrt(V) * (
        (1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / N) + EULER_GAMMA * stats.norm.ppf(1 - 1 / (N * math.e))
    )
    return probabilistic_sharpe(r, float(sr_star))
