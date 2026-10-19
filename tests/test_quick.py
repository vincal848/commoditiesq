"""Shortcuts: cq.curve, cq.market, cq.price, cq.greeks.

Goals:
- the shortcuts give exactly what the long path gives (same curve, same settles, same price);
- realised vols and correlations equal a hand computation on the same returns window;
- nothing after `asof` is used (a market built with later data on disk is identical);
- the rate is the latest FRED 3-month bill on or before asof, continuously compounded;
- default engines: Black-76, Margrabe at zero strike, Kirk, Turnbull-Wakeman; LSMC products
  ask for an engine.
"""

import gzip
import math
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import commoditiesq as cq
from commoditiesq.curves import ForwardCurve
from commoditiesq.data import http
from commoditiesq.data.datasets import FuturesQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.data.fetchers.eia import FUTURES_SERIES
from commoditiesq.models import contract_returns
from commoditiesq.pricing import AveragePriceOption, EuropeanOption, SpreadOption, StorageContract
from commoditiesq.pricing.engines import Black76, Kirk, Margrabe, TurnbullWakeman
from commoditiesq.quick import default_engine

FIXTURES = Path(__file__).parent / "fixtures"
ASOF = date(2024, 4, 5)  # a Friday; the recorded EIA files end here
RATES = b"observation_date,DTB3\n2024-04-02,5.24\n2024-04-03,5.23\n2024-04-04,5.22\n2024-04-05,\n"
# Made-up Treasury yields (percent) by FRED id: a mildly inverted curve, as in spring 2024.
CMT = {"DGS1MO": 5.48, "DGS3MO": 5.45, "DGS6MO": 5.38, "DGS1": 5.05, "DGS2": 4.70, "DGS3": 4.50,
       "DGS5": 4.35, "DGS7": 4.36, "DGS10": 4.39, "DGS20": 4.62, "DGS30": 4.55}  # fmt: skip


def _fred(series: str) -> bytes:
    if series == "DTB3":
        return RATES
    rows = [f"2024-0{m}-{d:02d},{CMT[series] + 0.01 * d}" for m, d in ((3, 1), (4, 3), (4, 4))]
    return ("observation_date," + series + "\n" + "\n".join(rows) + "\n").encode()


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Serve EIA futures files and FRED rates from fixtures; record every URL asked for."""
    asked: list[str] = []

    def get(url: str, params: dict[str, str] | None = None, **_: object) -> bytes | None:
        asked.append(url)
        if "fredgraph" in url:
            assert params is not None
            return _fred(params["id"])
        name = url.rsplit("/", 1)[1].removesuffix(".xls")
        path = FIXTURES / f"eia_{name}.xls.gz"
        return gzip.decompress(path.read_bytes()) if path.exists() else None

    monkeypatch.setattr(http, "get", get)
    return asked


def _settles(roots: tuple[str, ...], start: date, end: date) -> pl.DataFrame:
    raw = {}
    for root in roots:
        for n in range(1, 5):
            raw[f"{root}{n}"] = gzip.decompress(
                (FIXTURES / f"eia_{FUTURES_SERIES[root][n - 1]}.xls.gz").read_bytes()
            )
    return fetcher("futures_settlements", "eia").transform(raw, FuturesQuery(start, end, roots, 4))


def test_curve_is_the_long_path_in_one_line(tmp_path: Path) -> None:
    c = cq.curve("CL", ASOF, data_home=tmp_path)
    expected = ForwardCurve.from_settlements(_settles(("CL",), date(2024, 3, 1), ASOF), "CL", ASOF)
    assert c.labels == expected.labels
    assert c.price.tolist() == expected.price.tolist()
    # A Sunday gives Friday's curve.
    assert cq.curve("CL", ASOF + timedelta(days=2), data_home=tmp_path).asof == ASOF


def _hand(settles: pl.DataFrame, asof: date, window: int) -> tuple[float, float, float]:
    """Front-position returns of CL and NG on the dates both have, up to asof, the last `window`."""
    frames = []
    for root in ("CL", "NG"):
        d, r = contract_returns(settles.filter(pl.col("trade_date") <= asof), root)
        frames.append(pl.DataFrame({"date": d.astype("datetime64[D]"), root: r[:, 0]}))
    both = frames[0].join(frames[1], on="date").sort("date").tail(window)
    cl, ng = both["CL"].to_numpy(), both["NG"].to_numpy()
    year = math.sqrt(252)
    return (
        float(np.std(cl, ddof=1) * year),
        float(np.std(ng, ddof=1) * year),
        float(np.corrcoef(cl, ng)[0, 1]),
    )


def test_market_forwards_vols_correlations_and_rate(tmp_path: Path) -> None:
    m = cq.market(["CL", "NG"], ASOF, window=63, data_home=tmp_path)
    settles = _settles(("CL", "NG"), date(2023, 10, 1), ASOF)
    today = settles.filter(pl.col("trade_date") == ASOF).sort("root", "delivery_start")
    for code, settle in today.select("contract", "settle").iter_rows():
        assert m.forward(code) == settle
    front = {r: today.filter(pl.col("root") == r)["settle"][0] for r in ("CL", "NG")}
    assert m.forward("CL") == front["CL"]
    assert m.curves["NG"].price.tolist() == today.filter(pl.col("root") == "NG")["settle"].to_list()

    cl_vol, ng_vol, rho = _hand(settles, ASOF, 63)
    assert m.vol("CL") == pytest.approx(cl_vol, rel=1e-12)
    assert m.vol("NG") == pytest.approx(ng_vol, rel=1e-12)
    assert m.corr("CL", "NG") == pytest.approx(rho, rel=1e-12)
    assert 0.1 < m.vol("CL") < 1.0
    assert m.vol(today["contract"][0]) == m.vol("CL")  # the front contract by its code
    # The Treasury curve of 4 Apr (the latest on or before 5 Apr); rate is its 3-month zero.
    assert m.discount_curve is not None
    assert m.discount_curve.zero(0.25) == pytest.approx(2 * math.log1p((CMT["DGS3MO"] + 0.04) / 200))
    assert m.rate == m.discount_curve.zero(0.25)


def test_market_uses_nothing_after_asof(tmp_path: Path) -> None:
    """The recorded files run to April 2024; a market as of 1 March must match a hand
    computation on data cut at 1 March, so no later settle leaks into forwards or vols."""
    asof = date(2024, 3, 1)
    m = cq.market(["CL", "NG"], asof, data_home=tmp_path, rate=0.05)
    settles = _settles(("CL", "NG"), date(2023, 9, 1), date(2024, 4, 5))
    cl_vol, ng_vol, rho = _hand(settles, asof, 63)
    assert (m.vol("CL"), m.vol("NG"), m.corr("CL", "NG")) == pytest.approx((cl_vol, ng_vol, rho), rel=1e-12)
    on_the_day = settles.filter((pl.col("root") == "CL") & (pl.col("trade_date") == asof)).sort(
        "delivery_start"
    )
    assert m.forward("CL") == on_the_day["settle"][0]
    assert all(c.asof == asof for c in m.curves.values())


def test_price_and_greeks_pick_the_standard_engine(tmp_path: Path) -> None:
    m = cq.market(["CL", "NG"], ASOF, data_home=tmp_path, rate=0.05)
    front = m.curves["CL"].labels[0]
    opt = EuropeanOption(front, 90.0, ASOF + timedelta(days=30), "call")
    assert cq.price(opt, m) == Black76().price(opt, m)
    spark = SpreadOption("CL", "NG", ratio=10.0, strike=50.0, expiry=ASOF + timedelta(days=60))
    assert cq.price(spark, m) == Kirk().price(spark, m)
    exchange = replace(spark, strike=0.0)
    assert cq.price(exchange, m) == Margrabe().price(exchange, m)
    assert isinstance(default_engine(exchange), Margrabe)  # exact at zero strike
    assert isinstance(default_engine(spark), Kirk)
    apo = AveragePriceOption("CL", 85.0, tuple(date(2024, 5, d) for d in range(1, 29, 3)))
    assert cq.price(apo, m) == TurnbullWakeman().price(apo, m)
    g = cq.greeks(opt, m)
    assert 0 < g["delta"] < 1
    assert g["vega"] > 0
    storage = StorageContract("NG", date(2024, 5, 1), date(2024, 9, 30), 100.0, 4.0, 8.0)
    with pytest.raises(ValueError, match="LSMC"):
        cq.price(storage, m)


def test_vol_overrides_and_errors(tmp_path: Path) -> None:
    m = cq.market(["CL"], ASOF, data_home=tmp_path, rate=0.05, vols={"CL": 0.4})
    assert m.vol("CL") == 0.4
    assert m.vol(m.curves["CL"].labels[1]) != 0.4  # only the named underlying changes
    with pytest.raises(ValueError, match=r"no BZ settlements|no EIA futures series"):
        cq.market(["BZ"], ASOF, data_home=tmp_path, rate=0.05)
    with pytest.raises(ValueError, match="no CL settlements"):
        cq.curve("CL", date(1980, 1, 1), data_home=tmp_path)


def test_risk_free_rate_series_and_missing(tmp_path: Path, offline: list[str]) -> None:
    assert cq.risk_free_rate(ASOF, data_home=tmp_path) == pytest.approx(math.log1p(0.0522))
    with pytest.raises(ValueError, match="no tbill_3m rate"):
        cq.risk_free_rate(date(2024, 4, 1), data_home=tmp_path)


def test_the_quickstart_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first code block of docs/quickstart.md, executed on the recorded data."""
    monkeypatch.setenv("COMMODITIESQ_DATA", str(tmp_path))
    text = (Path(__file__).parents[1] / "docs" / "quickstart.md").read_text()
    code = text.split("```python\n", 1)[1].split("```", 1)[0]
    scope: dict[str, object] = {}
    exec(compile(code, "quickstart.md", "exec"), scope)
    m = scope["market"]
    assert isinstance(m, cq.pricing.Market)
    for name in ("call", "spread", "apo"):
        value = cq.price(scope[name], m)
        assert np.isfinite(value)
        assert value > 0
