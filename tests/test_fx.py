"""Currencies: FRED FX rates, a book in US dollars, the fx line of the explain, fx shocks.

Goals:
- the FRED fetcher gives US dollars per unit for both quoting conventions (EUR/USD is quoted
  in dollars, USD/JPY in yen, so yen is inverted), drops holidays and is stamped a week late;
- cq.fx_rates takes the latest rate on or before the date, never a later one;
- portfolio_value converts each position at its currency's rate; USD needs no rate;
- the explain of a pound position splits its dollar PnL exactly, with an fx line of
  q v1 (fx1 - fx0) and the price lines converted at the start rate;
- scenarios and VaR shocks move fx rates, and a shock to a missing currency raises;
- a curve in pence converts to dollars per whole unit.
"""

from datetime import date, datetime, timedelta

import numpy as np
import pytest

import commoditiesq as cq
from commoditiesq.curves import ForwardCurve
from commoditiesq.data import http
from commoditiesq.data.datasets import FxQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.instruments import NBP, quote_currency
from commoditiesq.pricing import Future, Market
from commoditiesq.pricing.engines import Black76
from commoditiesq.quick import _root_fx
from commoditiesq.risk import Position, Scenario, pnl_explain, portfolio_value, stress
from commoditiesq.risk.var import shocked

ASOF = date(2024, 4, 5)
B76 = Black76()
# Made-up rates in FRED's own quoting: DEXUSUK is USD per GBP, DEXJPUS is JPY per USD.
FRED = {
    "DEXUSUK": b"observation_date,DEXUSUK\n2024-04-03,1.2600\n2024-04-04,1.2650\n"
    b"2024-04-05,\n2024-04-08,1.2700\n",
    "DEXJPUS": b"observation_date,DEXJPUS\n2024-04-03,151.50\n2024-04-04,150.00\n",
    "DEXUSEU": b"observation_date,DEXUSEU\n2024-04-04,1.0800\n2024-04-05,1.0850\n",
}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    asked: list[str] = []

    def get(url: str, params: dict[str, str] | None = None, **_: object) -> bytes | None:
        assert params is not None
        assert "fredgraph" in url
        asked.append(params["id"])
        return FRED.get(params["id"])

    monkeypatch.setattr(http, "get", get)
    return asked


def test_fred_transform_both_quoting_conventions() -> None:
    f = fetcher("fx_rates", "fred")
    q = FxQuery(date(2024, 4, 1), date(2024, 4, 5), ("GBP", "JPY"))
    out = f.transform({"GBP": FRED["DEXUSUK"], "JPY": FRED["DEXJPUS"]}, q)
    gbp = out.filter(out["base"] == "GBP")
    # The blank holiday row is dropped and 2024-04-08 is outside the query.
    assert gbp["usd_per_unit"].to_list() == [1.26, 1.265]
    jpy = out.filter(out["base"] == "JPY")["usd_per_unit"].to_list()
    assert jpy == pytest.approx([1 / 151.5, 1 / 150.0])
    assert set(out["currency"]) == {"USD"}
    first = out.row(0, named=True)
    assert first["available_utc"] - first["ts_utc"] == timedelta(days=7)
    with pytest.raises(ValueError, match="no FRED FX series"):
        f.extract(FxQuery(ASOF, ASOF, ("XYZ",)))


def test_fx_rates_latest_on_or_before(tmp_path: object) -> None:
    rates = cq.fx_rates(ASOF, ("GBP", "EUR", "JPY"), data_home=tmp_path)
    # GBP: the 5th is blank, so the 4th; never the 8th. EUR has the 5th itself.
    assert rates == pytest.approx({"GBP": 1.265, "EUR": 1.085, "JPY": 1 / 150.0})
    with pytest.raises(ValueError, match="no GBP rate"):
        cq.fx_rates(date(2024, 4, 2), ("GBP",), data_home=tmp_path)


def test_market_fetches_only_the_currencies_its_roots_need(tmp_path: object, offline: list[str]) -> None:
    assert _root_fx(["CL", "NG"], ASOF, {"data_home": tmp_path}) == {}
    assert offline == []
    fx = _root_fx(["CL", "NBP"], ASOF, {"data_home": tmp_path})
    assert fx == pytest.approx({"GBP": 1.265})
    assert offline == ["DEXUSUK"]


def _m(F: float, gbp: float, asof: date = ASOF) -> Market:
    return Market(
        asof=asof, rate=0.04, forwards={"NBP": F, "CL": 80.0}, vols={"NBP": 0.5, "CL": 0.3}, fx={"GBP": gbp}
    )


def test_portfolio_value_converts_each_position() -> None:
    m = _m(0.80, 1.25)  # 80 pence = 0.80 GBP a therm
    assert m.fx_rate("USD") == 1.0
    with pytest.raises(KeyError, match="no fx rate for 'EUR'"):
        m.fx_rate("EUR")
    book = [Position(Future("NBP"), B76, 1000.0, "GBP"), Position(Future("CL"), B76, 10.0)]
    assert portfolio_value(book, m) == pytest.approx(1000 * 0.80 * 1.25 + 10 * 80.0)
    with pytest.raises(KeyError, match="no fx rate"):
        portfolio_value([Position(Future("NBP"), B76, 1.0, "EUR")], m)


def test_explain_fx_line_is_exact() -> None:
    start, end = _m(0.80, 1.25), _m(0.84, 1.30, ASOF + timedelta(days=1))
    q = 1000.0
    book = [Position(Future("NBP"), B76, q, "GBP")]
    by = {r["component"]: r["pnl"] for r in pnl_explain(book, start, end).iter_rows(named=True)}
    assert by["actual"] == pytest.approx(portfolio_value(book, end) - portfolio_value(book, start))
    assert by["fx"] == pytest.approx(q * 0.84 * (1.30 - 1.25))
    assert by["delta"] == pytest.approx(q * 0.04 * 1.25)  # the price move, at the start rate
    assert abs(by["unexplained"]) < 1e-9
    # A dollar position has no fx line.
    usd = pnl_explain([Position(Future("CL"), B76, 1.0)], start, end)
    assert usd.filter(usd["component"] == "fx")["pnl"][0] == 0.0


def test_scenarios_and_shocks_move_fx() -> None:
    m = _m(0.80, 1.25)
    book = [Position(Future("NBP"), B76, 1000.0, "GBP")]
    base = portfolio_value(book, m)
    sterling = Scenario("sterling -10%", {}, fx_shocks={"GBP": float(np.log(0.9))})
    out = stress(book, m, [sterling])
    assert out["pnl"][0] == pytest.approx(-0.1 * base)
    assert shocked(m, {}, fx_returns={"GBP": float(np.log(1.1))}).fx_rate("GBP") == pytest.approx(1.375)
    with pytest.raises(KeyError, match="no fx rate"):
        Scenario("euro", {}, fx_shocks={"EUR": 0.1}).apply(m)
    with pytest.raises(KeyError, match="no fx rate"):
        shocked(m, {}, fx_returns={"EUR": 0.1})


def test_curve_in_pence_converts_to_dollars() -> None:
    assert quote_currency("GBp/therm") == ("GBP", 0.01)
    assert quote_currency("EUR/MWh") == ("EUR", 1.0)
    assert NBP.currency == "GBP"
    c = ForwardCurve(
        ASOF, ("NBPK24", "NBPM24"),
        np.array(["2024-05-01", "2024-06-01"], dtype="datetime64[D]"),
        np.array(["2024-05-31", "2024-06-30"], dtype="datetime64[D]"),
        np.array([80.0, 76.0]), "GBp/therm",
    )  # fmt: skip
    usd = c.in_currency(1.25, "USD")
    assert usd.unit == "USD/therm"
    assert usd.price.tolist() == pytest.approx([1.0, 0.95])
    assert usd.labels == c.labels
    with pytest.raises(ValueError, match="positive"):
        c.in_currency(0.0, "USD")


def test_fx_rows_validate_against_the_schema() -> None:
    f = fetcher("fx_rates", "fred")
    out = f.transform({"EUR": FRED["DEXUSEU"]}, FxQuery(date(2024, 4, 1), ASOF, ("EUR",)))
    assert out["ts_utc"].dtype.time_zone == "UTC"  # type: ignore[attr-defined]
    assert out["available_utc"][0] == datetime(2024, 4, 11, tzinfo=out["available_utc"][0].tzinfo)
