"""US petroleum supply/demand balance from the EIA weekly balance sheet (WPSR Table 1, psw01.xls).

Goals:
- the fetcher returns WPSR Table 1 lines under readable names, matching the published table for the
  week ending 2 Oct 2026, stamped at the Wednesday 10:30 ET release;
- the balance identities close: the residual of each balance is EIA's own adjustment line, to rounding;
- the weekly commercial crude stock-change estimate uses only earlier weeks, collapses to the actual
  change when every flow is known, and is scored out of sample against the 5-year average.
"""

import gzip
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path

import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import PetroleumSupplyQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.evaluation import diebold_mariano, mae
from commoditiesq.fundamentals import balance as bal

FIXTURES = Path(__file__).parent / "fixtures"


@cache
def _supply(start: date = date(1982, 1, 1), end: date = date(2026, 12, 31)) -> pl.DataFrame:
    raw = {"psw01": gzip.decompress((FIXTURES / "eia_psw01.xls.gz").read_bytes())}
    out = fetcher("petroleum_supply", "eia").transform(raw, PetroleumSupplyQuery(start, end))
    return validate(out, "petroleum_supply")


@cache
def _wide() -> pl.DataFrame:
    return bal.to_wide(_supply())


def test_latest_week_matches_published_table_1() -> None:
    week = _supply().filter(pl.col("period_end") == date(2026, 10, 2))
    got = dict(zip(week["series"], week["value"], strict=True))
    expected = {
        "crude_production": 13_979,
        "crude_transfers": 447,
        "crude_imports": 6_840,
        "crude_exports": 4_765,
        "crude_stock_change": -567,
        "crude_commercial_change": -455,
        "crude_spr_change": -112,
        "crude_adjustment": -589,
        "refinery_crude_input": 16_480,
        "other_production": 10_203,
        "product_imports": 1_463,
        "product_exports": 8_073,
        "product_stock_change": -532,
        "product_adjustment": 238,
        "product_transfers": -447,
        "products_supplied": 20_396,
        "gasoline_supplied": 8_769,
        "distillate_supplied": 3_650,
        "jet_supplied": 1_696,
    }
    assert got == expected
    assert set(week["unit"]) == {"kb/d"}
    assert set(week["region"]) == {"US"}
    # Wednesday 7 Oct 2026, 10:30 EDT.
    assert set(week["available_utc"]) == {datetime(2026, 10, 7, 14, 30, tzinfo=UTC)}


def test_query_filters_dates_and_series() -> None:
    raw = {"psw01": gzip.decompress((FIXTURES / "eia_psw01.xls.gz").read_bytes())}
    q = PetroleumSupplyQuery(date(2020, 1, 1), date(2020, 12, 31), series=("crude_imports",))
    out = fetcher("petroleum_supply", "eia").transform(raw, q)
    assert set(out["series"]) == {"crude_imports"}
    dates = out["period_end"].to_list()
    assert min(dates) >= date(2020, 1, 1)
    assert max(dates) <= date(2020, 12, 31)
    assert out.height == 52
    bad = PetroleumSupplyQuery(date(2020, 1, 1), date(2020, 2, 1), ("x",))
    with pytest.raises(ValueError, match="unknown"):
        fetcher("petroleum_supply", "eia").extract(bad)


@pytest.mark.parametrize("balance", [bal.CRUDE, bal.PRODUCTS], ids=["crude", "products"])
def test_residual_is_eias_adjustment(balance: bal.Balance) -> None:
    """The balancing item EIA publishes is exactly what makes supply equal disposition (to rounding)."""
    wide = _wide().drop_nulls([*balance.supply, *balance.disposition, balance.adjustment])
    gap = (balance.residual(wide) - wide[balance.adjustment]).abs().to_numpy()
    assert wide.height > (1100 if balance is bal.CRUDE else 800)  # crude lines from 2001, products from 2010
    assert gap.max() <= 3  # each line is rounded to 1 kb/d
    assert gap.mean() < 1


def test_residual_signs() -> None:
    week = _wide().filter(pl.col("period_end") == date(2026, 10, 2))
    # Crude: exports + stock change + refinery input - (production + transfers + imports).
    assert bal.CRUDE.residual(week)[0] == 4_765 - 567 + 16_480 - (13_979 + 447 + 6_840)
    # Products: exports + stock change + supplied - (refinery input + other production + imports + transfers).
    assert bal.PRODUCTS.residual(week)[0] == 8_073 - 532 + 20_396 - (16_480 + 10_203 + 1_463 - 447)


def test_commercial_crude_balance_closes_with_spr_split_out() -> None:
    wide = _wide().drop_nulls()
    total = wide["crude_commercial_change"] + wide["crude_spr_change"]
    assert (total - wide["crude_stock_change"]).abs().to_numpy().max() <= 2


def test_estimate_equals_actual_when_flows_are_known() -> None:
    """Forecasting every flow perfectly must reproduce the reported change, up to EIA rounding."""
    wide = _wide().filter(pl.col("period_end") >= date(2015, 1, 1))
    exact = bal.solve(wide, bal.CRUDE_COMMERCIAL, "crude_commercial_change")
    assert (exact - wide["crude_commercial_change"]).abs().to_numpy().max() <= 3


def test_estimate_uses_only_earlier_weeks() -> None:
    wide = _wide().filter(pl.col("period_end") >= date(2010, 1, 1))
    cut = date(2024, 6, 7)
    full = bal.estimate_stock_change(wide, first_year=2024).filter(pl.col("period_end") == cut)
    # Corrupt the target week and everything after it: the estimate for that week cannot change.
    tampered = wide.with_columns(
        pl.when(pl.col("period_end") >= cut).then(pl.lit(1e9)).otherwise(pl.col(c)).alias(c)
        for c in wide.columns[1:]
    )
    again = bal.estimate_stock_change(tampered, first_year=2024).filter(pl.col("period_end") == cut)
    assert again["predicted"][0] == pytest.approx(full["predicted"][0])
    assert again["benchmark"][0] == pytest.approx(full["benchmark"][0])


def _scores(
    balance: bal.Balance,
    target: str,
    first: date,
    first_year: int,
    persistent: tuple[str, ...] = bal.PERSISTENT,
    last_value: tuple[str, ...] = bal.LAST_VALUE,
) -> dict[str, float]:
    wide = _wide().filter(pl.col("period_end") >= first)
    result = bal.estimate_stock_change(wide, first_year, balance, target, 4, persistent, last_value)
    last_week = wide.select("period_end", pl.col(target).shift(1).alias("rw"))
    rw = last_week.join(result, on="period_end")["rw"].to_numpy()
    a, model, bench = (result[c].to_numpy() for c in ("actual", "predicted", "benchmark"))
    return {
        "n": a.size,
        "model": mae(a, model),
        "bench": mae(a, bench),
        "p_model_vs_bench": diebold_mariano(a - model, a - bench, loss="absolute")[1],
        "stat_rw_vs_bench": diebold_mariano(a - rw, a - bench, loss="absolute")[0],
        "p_rw_vs_bench": diebold_mariano(a - rw, a - bench, loss="absolute")[1],
    }


def test_crude_estimate_ties_the_five_year_average() -> None:
    """A negative result, kept on purpose. Commercial crude change, 2016 onward (kb/d): forecasting the
    flows from earlier weeks does no better than the 5-year average (about 600 kb/d MAE, 4 mb a week).
    Imports, exports and EIA's adjustment each miss by 400-550 kb/d and none is predictable before the
    report. Both beat last week's change, which is significantly worse."""
    s = _scores(bal.CRUDE_COMMERCIAL, "crude_commercial_change", date(2008, 1, 1), 2016)
    assert s["n"] > 500
    assert abs(s["model"] / s["bench"] - 1) < 0.05
    assert s["p_model_vs_bench"] > 0.05
    assert s["stat_rw_vs_bench"] > 0
    assert s["p_rw_vs_bench"] < 0.01


def test_product_stocks_are_seasonal_the_five_year_average_wins() -> None:
    """Product stocks follow the calendar (summer gasoline, winter distillate), which the 5-year average
    captures and a flow-by-flow forecast does not: the benchmark is significantly better."""
    s = _scores(
        bal.PRODUCTS, "product_stock_change", date(2010, 6, 4), 2017,
        persistent=("refinery_crude_input", "other_production"), last_value=(),
    )  # fmt: skip
    assert s["n"] > 450
    assert s["bench"] < s["model"]
    assert s["p_model_vs_bench"] < 0.01
