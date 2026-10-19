"""Option settlements to vol surfaces, and exchange margin tables.

Goals:
- option settlements conform from vendor shapes (C/P kinds, Bloomberg underlyings);
- settlements priced from a known smile come back as that smile: implied vols at each strike to
  1e-6, and the fitted surface at the money;
- only out-of-the-money, priced quotes are used; the root reads its front contract's surface;
- outright margins are contracts x the rate in force for the delivery month; uncovered months
  and options raise;
- the implied scan range makes span_margin give exactly the exchange's rate for an outright.
"""

import math
from dataclasses import replace
from datetime import UTC, date, datetime, time

import numpy as np
import polars as pl
import pytest

from commoditiesq.curves import ForwardCurve
from commoditiesq.data import conform
from commoditiesq.desk import implied_scan_ranges, outright_margins, span_margin
from commoditiesq.pricing import EuropeanOption, Future, Market, surfaces_from_settlements, with_surfaces
from commoditiesq.pricing.engines import Black76
from commoditiesq.risk.var import Position

ASOF = date(2024, 4, 5)
EXPIRY = date(2024, 5, 16)
B76 = Black76()
F, RATE = 86.91, 0.05


SETTLED = {"available_time": time(17, 30), "tz": "America/New_York"}  # settles known at 17:30 ET


def smile(k: float) -> float:
    """A skewed smile in log-moneyness: puts richer, as in crude."""
    return 0.32 - 0.08 * k + 0.25 * k * k


def _settles() -> pl.DataFrame:
    """CLM24 options at strikes 70-105, priced by Black-76 on the smile, as a vendor ships them."""
    rows = []
    for K in np.arange(70.0, 105.5, 2.5):
        vol = smile(math.log(K / F))
        for kind in ("C", "P"):
            opt = EuropeanOption("X", float(K), EXPIRY, "call" if kind == "C" else "put")
            mv = Market(asof=ASOF, rate=RATE, forwards={"X": F}, vols={"X": vol})
            rows.append(
                ("2024-04-05", "CLM4 Comdty", EXPIRY.isoformat(), float(K), kind, B76.price(opt, mv), 10, 100)
            )
    raw = pl.DataFrame(rows, schema=["date", "und", "exp", "strike", "pc", "px", "vol", "oi"], orient="row")
    names = {"date": "trade_date", "und": "underlying", "exp": "expiry", "pc": "kind", "px": "settle",
             "vol": "volume", "oi": "open_interest"}  # fmt: skip
    return conform(raw, "option_settlements", rename=names, unit="USD/bbl", currency="USD", **SETTLED)  # type: ignore[arg-type]


def _futures() -> pl.DataFrame:
    raw = pl.DataFrame({"trade_date": ["2024-04-05"], "contract": ["CLM24"], "settle": [F]})
    blanks = ("volume", "open_interest")
    return conform(raw, "futures_settlements", unit="USD/bbl", currency="USD", fill_null=blanks, **SETTLED)  # type: ignore[arg-type]


def _curve(labels: tuple[str, ...], starts: list[str], ends: list[str], prices: list[float]) -> ForwardCurve:
    day = "datetime64[D]"
    s, e = np.array(starts, dtype=day), np.array(ends, dtype=day)
    return ForwardCurve(ASOF, labels, s, e, np.array(prices), "USD/bbl")


def test_option_settlements_conform() -> None:
    s = _settles()
    assert set(s["kind"]) == {"call", "put"}
    assert set(s["underlying"]) == {"CLM24"}
    assert set(s["root"]) == {"CL"}
    assert s["available_utc"][0] == datetime(2024, 4, 5, 21, 30, tzinfo=UTC)
    bad = pl.DataFrame({"trade_date": ["2024-04-05"], "underlying": ["CLM24"], "expiry": ["2024-05-16"],
                        "strike": [80.0], "kind": ["X"], "settle": [1.0]})  # fmt: skip
    with pytest.raises(ValueError, match="call or put"):
        conform(bad, "option_settlements", fill_null=("volume", "open_interest"), available_time=time(17))


def test_settlements_come_back_as_their_smile() -> None:
    out = surfaces_from_settlements(_settles(), _futures(), ASOF, "CL", RATE)
    q = out.quotes
    # Out of the money only: calls at or above the forward, puts below.
    assert (q.filter(pl.col("kind") == "call")["strike"] >= F).all()
    assert (q.filter(pl.col("kind") == "put")["strike"] < F).all()
    assert q.height == 15  # 70..85 puts (7), 87.5..105 calls (8)
    for K, vol in q.select("strike", "vol").iter_rows():
        assert vol == pytest.approx(smile(math.log(K / F)), abs=1e-6)
    surface = out.surfaces["CLM24"]
    assert surface.vol(F, F, EXPIRY) == pytest.approx(smile(0.0), abs=2e-3)  # SVI fit, not interpolation
    assert surface.vol(75.0, F, EXPIRY) == pytest.approx(smile(math.log(75 / F)), abs=5e-3)
    # Cheap quotes go: a minimum price above the wing premiums drops them.
    fewer = surfaces_from_settlements(_settles(), _futures(), ASOF, "CL", RATE, min_price=0.5).quotes
    assert fewer.height < q.height
    assert (fewer["price"] > 0.5).all()


def test_surfaces_go_into_the_market() -> None:
    out = surfaces_from_settlements(_settles(), _futures(), ASOF, "CL", RATE)
    curve = _curve(("CLM24",), ["2024-06-01"], ["2024-06-30"], [F])
    m = with_surfaces(Market(asof=ASOF, rate=RATE, forwards={"CL": F, "CLM24": F}, curves={"CL": curve}),
                      "CL", out.surfaces)  # fmt: skip
    put = EuropeanOption("CL", 75.0, EXPIRY, "put")
    assert m.vol("CL", strike=75.0, expiry=EXPIRY) == m.vol("CLM24", strike=75.0, expiry=EXPIRY)
    assert B76.price(put, m) == pytest.approx(
        B76.price(
            put, Market(asof=ASOF, rate=RATE, forwards={"CL": F}, vols={"CL": smile(math.log(75 / F))})
        ),
        rel=0.02,
    )


def test_missing_futures_settle_raises() -> None:
    other = _futures().with_columns(pl.lit("CLN24").alias("contract"))
    with pytest.raises(ValueError, match="no futures settle"):
        surfaces_from_settlements(_settles(), other, ASOF, "CL", RATE)


def _margins() -> pl.DataFrame:
    raw = pl.DataFrame({
        "effective_date": ["2024-03-01", "2024-03-01", "2024-04-01"],
        "root": ["CL", "CL", "CL"],
        "start_month": ["2024-05-01", "2024-07-01", "2024-05-01"],
        "end_month": ["2024-06-01", "2025-12-01", "2024-06-01"],
        "maintenance": [6000.0, 5000.0, 5500.0],  # April cuts the front months
        "initial": [6600.0, 5500.0, 6050.0],
    })  # fmt: skip
    return conform(raw, "exchange_margins", unit="USD/contract", currency="USD", available="effective_date")


def _market() -> Market:
    curve = _curve(
        ("CLM24", "CLN24"), ["2024-06-01", "2024-07-01"], ["2024-06-30", "2024-07-31"], [F, F - 0.6]
    )
    return Market(asof=ASOF, rate=RATE, forwards={"CL": F, "CLM24": F, "CLN24": F - 0.6}, vols={"CLM24": 0.3},
                  curves={"CL": curve})  # fmt: skip


def test_outright_margins_use_the_rate_in_force() -> None:
    m = _market()
    book = [Position(Future("CLM24"), B76, 3000.0), Position(Future("CLN24"), B76, -2000.0)]
    out = outright_margins(book, m, _margins())
    # June: the April cut (6,050 initial) replaces March's 6,600; July: March's 5,500 still holds.
    assert out["rate"].to_list() == [6050.0, 5500.0]
    assert out["margin"].to_list() == [3 * 6050.0, 2 * 5500.0]
    assert outright_margins(book, m, _margins(), initial=False)["rate"].to_list() == [5500.0, 5000.0]
    with pytest.raises(ValueError, match="not an outright"):
        outright_margins([Position(EuropeanOption("CLM24", 80.0, EXPIRY), B76, 1000.0)], m, _margins())
    early = replace(m, asof=date(2024, 2, 1))
    with pytest.raises(ValueError, match="no margin rates"):
        outright_margins(book, early, _margins())


def test_implied_scan_range_reproduces_the_rate() -> None:
    m = _market()
    scan = implied_scan_ranges(_margins(), m, ["CL"])
    assert scan["CL"] == pytest.approx(5500.0 / (1000 * F))
    est = span_margin([Position(Future("CLM24"), B76, 1000.0)], m, scan)
    assert est.total == pytest.approx(5500.0)
