"""Monte Carlo engine: lognormal futures by default, or any GaussianModel's own dynamics."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ...models.base import GaussianModel
from ..market import Market
from ..products import AveragePriceOption, EuropeanOption, SpreadOption, TollingAgreement
from .base import Engine

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class MonteCarlo(Engine):
    """Without a model, each futures price is lognormal with the market's vol (Black's world).

    With `model` and its factor state `x0`, a EuropeanOption on a futures
    contract (product.futures_expiry set) is priced under the model: factors
    are simulated to the option expiry and the futures price there is the
    model's forward, so the market's quoted forward is not used.
    """

    n_paths: int = 200_000
    seed: int | None = 0
    model: GaussianModel | None = None
    x0: F64 | None = None

    SUPPORTS = (EuropeanOption, SpreadOption, AveragePriceOption, TollingAgreement)

    def price(self, product: Any, market: Market) -> float:
        return self.price_with_error(product, market)[0]

    def price_with_error(self, product: Any, market: Market) -> tuple[float, float]:
        """(price, standard error of the estimate)."""
        self._check(product)
        rng = np.random.default_rng(self.seed)
        if isinstance(product, TollingAgreement):
            product.require_no_start_cost("MonteCarlo")
            pv = np.zeros(self.n_paths)
            for option in product.options():
                payoff, T = self._spread(option, market, rng)
                pv += (market.discount(T) if T > 0 else 1.0) * payoff
            pv *= product.mwh_per_day
            return float(pv.mean()), float(pv.std(ddof=1) / math.sqrt(pv.size))
        if isinstance(product, EuropeanOption):
            payoff, T = self._european(product, market, rng)
        elif isinstance(product, SpreadOption):
            payoff, T = self._spread(product, market, rng)
        else:
            payoff, T = self._average(product, market, rng)
        df = market.discount(T) if T > 0 else 1.0
        pv = df * payoff
        return float(pv.mean()), float(pv.std(ddof=1) / math.sqrt(pv.size))

    def _lognormal(self, F: float, sigma: float, T: float, z: F64) -> F64:
        return np.asarray(F * np.exp(sigma * math.sqrt(T) * z - 0.5 * sigma * sigma * T))

    @staticmethod
    def _call_put(x: F64, strike: float, kind: str) -> F64:
        return np.maximum(x - strike, 0.0) if kind == "call" else np.maximum(strike - x, 0.0)

    def _european(self, p: EuropeanOption, market: Market, rng: np.random.Generator) -> tuple[F64, float]:
        T = market.t(p.expiry)
        if self.model is None:
            z = rng.standard_normal(self.n_paths)
            F = market.forward(p.underlying)
            F_T = self._lognormal(F, market.vol(p.underlying, p.strike, p.expiry, F), T, z)
            return self._call_put(F_T, p.strike, p.kind), T
        if p.futures_expiry is None or self.x0 is None:
            raise ValueError("model-based pricing needs product.futures_expiry and the engine's x0")
        x_T = self.model.simulate(self.x0, np.array([0.0, T]), self.n_paths, seed=rng, measure="Q").factors[
            :, -1
        ]
        F_T = self.model.forward_at(x_T, T, market.t(p.futures_expiry))
        return self._call_put(F_T, p.strike, p.kind), T

    def _spread(self, p: SpreadOption, market: Market, rng: np.random.Generator) -> tuple[F64, float]:
        T = market.t(p.expiry)
        rho = market.corr(p.long, p.short)
        z1 = rng.standard_normal(self.n_paths)
        z2 = rho * z1 + math.sqrt(1 - rho * rho) * rng.standard_normal(self.n_paths)
        f1, f2 = market.forward(p.long, on=p.expiry), market.forward(p.short, on=p.expiry)
        F1 = self._lognormal(f1, market.vol(p.long, expiry=p.expiry, forward=f1), T, z1)
        F2 = self._lognormal(f2, market.vol(p.short, expiry=p.expiry, forward=f2), T, z2)
        return self._call_put(F1 - p.ratio * F2, p.strike, p.kind), T

    def _average(self, p: AveragePriceOption, market: Market, rng: np.random.Generator) -> tuple[F64, float]:
        future = p.check(market.asof)
        n = len(p.fixings)
        total = np.full(self.n_paths, float(sum(p.past_fixings)))
        # The smile enters as in Turnbull-Wakeman: at the strike, the forward average, the last fixing.
        mean_forward = float(np.mean([market.forward(p.underlying, on=d) for d in future])) if future else 0.0
        sigma = market.vol(p.underlying, p.strike, future[-1], mean_forward) if future else 0.0
        w = np.zeros(self.n_paths)  # Brownian motion driving the underlying
        t_prev = 0.0
        for d in future:
            t = max(market.t(d), 0.0)
            w = w + math.sqrt(t - t_prev) * rng.standard_normal(self.n_paths)
            total += market.forward(p.underlying, on=d) * np.exp(sigma * w - 0.5 * sigma * sigma * t)
            t_prev = t
        return self._call_put(total / n, p.strike, p.kind), market.t(p.pays_on)
