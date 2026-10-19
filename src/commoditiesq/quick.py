"""Shortcuts for the common path: a curve, a pricing market and a price in a line each.

    import commoditiesq as cq
    from datetime import date
    from commoditiesq.pricing import EuropeanOption, SpreadOption

    curve = cq.curve("CL", date(2024, 4, 5))
    market = cq.market(["CL", "NG"], date(2024, 4, 5))
    cq.price(EuropeanOption("CLM24", 85.0, date(2024, 5, 15), "call"), market)
    cq.price(SpreadOption("CL", "NG", ratio=10.0, strike=50.0, expiry=date(2024, 6, 1)), market)

Everything is as of the date given, using only settlements up to that date, so the same calls
work inside a backtest. The full API (cq.get, ForwardCurve, Market, the engines) is underneath
for anything these do not cover.

What cq.market fills in, and from where:
- forwards: each root's nearest contract (key "CL"), and every listed contract by its code
  ("CLM24"), from that day's settlements;
- curves: the root's ForwardCurve, for products that fix on delivery dates (APOs, spreads);
- vols and correlations: REALISED, from the last `window` daily same-contract log returns
  (annualized with 252 days), per contract position. No option prices are used; pass `vols=`
  or attach a calibrated VolSurface (Market.surfaces) when you have implied vols;
- discount_curve and rate: the US Treasury curve from FRED on that date, bootstrapped to zero
  rates (DiscountCurve.from_treasury); `rate` is its 3-month zero rate. Pass `rate=` for a flat
  rate instead (no curve).
- fx: US dollars per unit of each currency the roots are quoted in (GBP for NBP, EUR for TTF),
  the latest FRED H.10 rates on or before that date. Prices stay in their own currency; give
  positions a `currency` and the book converts (Position.currency).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from .curves import TREASURY_TENORS, DiscountCurve, ForwardCurve
from .data import get
from .instruments.products import SPECS
from .models.curve import contract_returns
from .pricing import (
    AmericanOption,
    AveragePriceOption,
    CommoditySwap,
    EuropeanOption,
    Future,
    Market,
    SpreadOption,
    StorageContract,
    SwapOption,
    SwingContract,
    TollingAgreement,
)
from .pricing import greeks as bump_greeks
from .pricing.engines import (
    Binomial,
    Black76,
    Engine,
    Kirk,
    Margrabe,
    SwaptionBlack,
    SwapValue,
    TurnbullWakeman,
)

TRADING_DAYS = 252
_LOOKBACK = timedelta(days=10)  # far enough back to find the last settlement before a long weekend


def _settlements(
    roots: Sequence[str], start: date, end: date, vendor: str, contracts: int, **kwargs: Any
) -> pl.DataFrame:
    return get(
        "futures_settlements", vendor, start=start, end=end, roots=list(roots), contracts=contracts, **kwargs
    )


def _last_day(frame: pl.DataFrame, root: str, asof: date) -> date:
    days = frame.filter((pl.col("root") == root) & (pl.col("trade_date") <= asof))["trade_date"]
    if days.is_empty():
        raise ValueError(f"no {root} settlements on or before {asof}")
    last: date = max(days.to_list())
    return last


def curve(root: str, asof: date, vendor: str = "eia", contracts: int = 4, **kwargs: Any) -> ForwardCurve:
    """The forward curve of `root` from its last settlement on or before `asof`.

    vendor: "eia" (keyless, CL and NG, nearest 4 contracts) or "datastream" (your WRDS
    exports, more roots and contracts). Extra keyword arguments go to cq.get (data_home, cache).
    """
    frame = _settlements([root], asof - _LOOKBACK, asof, vendor, contracts, **kwargs)
    return ForwardCurve.from_settlements(frame, root, _last_day(frame, root, asof))


def market(
    roots: Sequence[str],
    asof: date,
    vendor: str = "eia",
    contracts: int = 4,
    window: int = 63,
    rate: float | None = None,
    vols: Mapping[str, float] | None = None,
    fx: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> Market:
    """A pricing Market for `roots` as of `asof`: forwards, curves, realised vols and
    correlations, and a rate (see the module docstring for where each comes from).

    window: trading days of returns behind the vols and correlations (63 is about 3 months).
    vols: overrides by underlying name ("CL", "CLM24"); everything else stays realised.
    fx: US dollars per unit by currency; fetched from FRED for non-USD roots when not given.
    """
    if not roots:
        raise ValueError("market needs at least one root")
    start = asof - timedelta(days=math.ceil(window * 7 / 5) + 21)  # window trading days, plus slack
    frame = _settlements(roots, start, asof, vendor, contracts, **kwargs).filter(pl.col("trade_date") <= asof)

    forwards: dict[str, float] = {}
    curves: dict[str, ForwardCurve] = {}
    names: dict[str, tuple[str, int]] = {}  # underlying name -> (root, contract position)
    columns: dict[tuple[str, int], pl.DataFrame] = {}
    for root in roots:
        day = _last_day(frame, root, asof)
        curves[root] = ForwardCurve.from_settlements(frame, root, day)
        today = frame.filter((pl.col("root") == root) & (pl.col("trade_date") == day)).sort("delivery_start")
        for k, (code, settle) in enumerate(today.select("contract", "settle").iter_rows(), start=1):
            forwards[code] = float(settle)
            names[code] = (root, k)
        forwards[root] = float(today["settle"][0])
        names[root] = (root, 1)
        dates, r = contract_returns(frame, root)
        for k in range(r.shape[1]):
            columns[(root, k + 1)] = pl.DataFrame(
                {"date": dates.astype("datetime64[D]"), f"{root}{k + 1}": r[:, k]}
            )

    # One table of returns by (root, position), on the dates all roots share, last `window` rows.
    keys = sorted(columns)
    table = columns[keys[0]]
    for key in keys[1:]:
        table = table.join(columns[key], on="date", how="inner")
    table = table.sort("date").tail(window)
    R = table.drop("date").to_numpy()
    col = {key: i for i, key in enumerate(keys)}

    def realised(i: int) -> float:
        x = R[:, i][np.isfinite(R[:, i])]
        if x.size < 20:
            raise ValueError(f"only {x.size} returns for {keys[i]}: need 20 or more (widen window or dates)")
        return float(np.std(x, ddof=1) * math.sqrt(TRADING_DAYS))

    def corr(i: int, j: int) -> float:
        ok = np.isfinite(R[:, i]) & np.isfinite(R[:, j])
        if ok.sum() < 20:
            raise ValueError(f"only {ok.sum()} common returns for {keys[i]} and {keys[j]}")
        return float(np.corrcoef(R[ok, i], R[ok, j])[0, 1])

    position_vol = {key: realised(i) for key, i in col.items()}
    vol_by_name = {name: position_vol[key] for name, key in names.items() if key in position_vol}
    vol_by_name.update(vols or {})
    pairs: dict[tuple[str, str], float] = {}
    listed = sorted(n for n in names if names[n] in col)
    cache: dict[tuple[int, int], float] = {}
    for a_i, a in enumerate(listed):
        for b in listed[a_i + 1 :]:
            i, j = sorted((col[names[a]], col[names[b]]))
            if i == j:
                pairs[(a, b)] = 1.0
                continue
            if (i, j) not in cache:
                cache[(i, j)] = corr(i, j)
            pairs[(a, b)] = cache[(i, j)]

    curve_ = None if rate is not None else discount_curve(asof, **_cache_args(kwargs))
    flat = rate if rate is not None else curve_.zero(0.25) if curve_ is not None else 0.0
    return Market(
        asof=asof,
        rate=flat,
        forwards=forwards,
        vols=vol_by_name,
        correlations=pairs,
        curves=curves,
        discount_curve=curve_,
        fx=dict(fx) if fx is not None else _root_fx(roots, asof, kwargs),
    )


def _root_fx(roots: Sequence[str], asof: date, kwargs: Mapping[str, Any]) -> dict[str, float]:
    needed = sorted({SPECS[r].currency for r in roots if r in SPECS} - {"USD"})
    return fx_rates(asof, needed, **_cache_args(kwargs)) if needed else {}


def fx_rates(asof: date, currencies: Sequence[str] = ("EUR", "GBP"), **kwargs: Any) -> dict[str, float]:
    """US dollars per unit of each currency: the latest FRED H.10 rate on or before `asof`."""
    frame = get("fx_rates", "fred", start=asof - _LOOKBACK, end=asof, currencies=tuple(currencies), **kwargs)
    frame = frame.filter(pl.col("ts_utc").dt.date() <= asof).sort("ts_utc")
    out = {}
    for ccy in currencies:
        rows = frame.filter(pl.col("base") == ccy)
        if rows.is_empty():
            raise ValueError(f"no {ccy} rate on or before {asof}")
        out[ccy] = float(rows["usd_per_unit"][-1])
    return out


def _cache_args(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k in ("data_home", "cache", "now")}


def discount_curve(asof: date, **kwargs: Any) -> DiscountCurve:
    """The US Treasury zero curve on `asof` (the latest yields published on or before it),
    bootstrapped from FRED constant-maturity yields."""
    names = list(TREASURY_TENORS)
    frame = get("interest_rates", "fred", start=asof - _LOOKBACK, end=asof, series=names, **kwargs)
    frame = frame.filter(pl.col("ts_utc").dt.date() <= asof)
    if frame.is_empty():
        raise ValueError(f"no Treasury yields on or before {asof}")
    latest = frame["ts_utc"].max()
    day = frame.filter(pl.col("ts_utc") == latest)
    return DiscountCurve.from_treasury(
        asof, dict(zip(day["series"].to_list(), day["rate"].to_list(), strict=True))
    )


def risk_free_rate(asof: date, series: str = "tbill_3m", **kwargs: Any) -> float:
    """The latest FRED short rate on or before `asof`, continuously compounded: ln(1 + y)."""
    rates = get("interest_rates", "fred", start=asof - _LOOKBACK, end=asof, series=[series], **kwargs)
    rates = rates.filter(pl.col("ts_utc").dt.date() <= asof)
    if rates.is_empty():
        raise ValueError(f"no {series} rate on or before {asof}")
    return math.log1p(float(rates.sort("ts_utc")["rate"][-1]))


def default_engine(product: Any) -> Engine:
    """The engine cq.price uses: Black-76 for European options on futures and futures, a
    2000-step binomial tree for American options (exact to about a cent; BjerksundStensland
    is 300 times faster and within 0.2% to a year), Margrabe for
    zero-strike spreads (exact) and Kirk otherwise, Turnbull-Wakeman for average-price options.
    Storage, swing and tolling need model parameters, so they have no default."""
    if isinstance(product, EuropeanOption | Future):
        return Black76()
    if isinstance(product, AmericanOption):
        return Binomial()
    if isinstance(product, SpreadOption):
        return Margrabe() if product.strike == 0 else Kirk()
    if isinstance(product, AveragePriceOption):
        return TurnbullWakeman()
    if isinstance(product, CommoditySwap):
        return SwapValue()
    if isinstance(product, SwapOption):
        return SwaptionBlack()
    if isinstance(product, StorageContract | SwingContract | TollingAgreement):
        raise ValueError(
            f"{type(product).__name__} needs an LSMC engine with spot dynamics, e.g. "
            "cq.price(contract, market, LSMC(kappa=5.0, sigma=0.5))"
        )
    raise ValueError(f"no default engine for {type(product).__name__}; pass engine=")


def price(product: Any, market: Market, engine: Engine | None = None) -> float:
    """Price `product` in `market` with `engine`, or the default engine for its type."""
    return (engine or default_engine(product)).price(product, market)


def greeks(product: Any, market: Market, engine: Engine | None = None) -> dict[str, float]:
    """Delta, gamma and vega by bump and reprice, with the same default engine as price()."""
    return bump_greeks(engine or default_engine(product), product, market)


def with_vols(m: Market, vols: Mapping[str, float]) -> Market:
    """A copy of `m` with some vols replaced (an implied vol you trust over the realised one)."""
    return replace(m, vols={**m.vols, **vols})
