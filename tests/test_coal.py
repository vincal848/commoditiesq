"""Coal: ICE API2 Rotterdam and Newcastle futures, coal heat content, dark spreads, EIA-923 fuel costs.

Goals:
- expiries equal ICE's published last trading days for every listed month (Oct 2026 - Dec 2031),
  including Christmas, Good Friday and Boxing Day shifts;
- a $/t coal price converts to $/MMBtu at the contracts' 6,000 kcal/kg NAR basis;
- the dark spread is power minus fuel, VOM and carbon, the same margin as the spark spread;
- EIA-923 fuel receipts parse to $/MMBtu with withheld costs null, stamped when EIA publishes;
- the delivered-cost average is MMBtu-weighted over reported costs only.
"""

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.core.units import HEAT_CONTENT, convert_price, dark_spread, spark_spread
from commoditiesq.data.datasets import FuelReceiptsQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.fundamentals import delivered_fuel_cost
from commoditiesq.instruments.products import ATW, NCF, SPECS

FIXTURES = Path(__file__).parent / "fixtures"

# ICE expiry pages for API2 Rotterdam (product 243) and globalCOAL Newcastle (1137), retrieved Oct 2026;
# both list the same last trading days.
ICE_LTD = """
Oct26 10/30/2026 Nov26 11/27/2026 Dec26 12/24/2026 Jan27 1/29/2027 Feb27 2/26/2027 Mar27 3/25/2027
Apr27 4/30/2027 May27 5/28/2027 Jun27 6/25/2027 Jul27 7/30/2027 Aug27 8/27/2027 Sep27 9/24/2027
Oct27 10/29/2027 Nov27 11/26/2027 Dec27 12/31/2027 Jan28 1/28/2028 Feb28 2/25/2028 Mar28 3/31/2028
Apr28 4/28/2028 May28 5/26/2028 Jun28 6/30/2028 Jul28 7/28/2028 Aug28 8/25/2028 Sep28 9/29/2028
Oct28 10/27/2028 Nov28 11/24/2028 Dec28 12/29/2028 Jan29 1/26/2029 Feb29 2/23/2029 Mar29 3/29/2029
Apr29 4/27/2029 May29 5/25/2029 Jun29 6/29/2029 Jul29 7/27/2029 Aug29 8/31/2029 Sep29 9/28/2029
Oct29 10/26/2029 Nov29 11/30/2029 Dec29 12/28/2029 Jan30 1/25/2030 Feb30 2/22/2030 Mar30 3/29/2030
Apr30 4/26/2030 May30 5/31/2030 Jun30 6/28/2030 Jul30 7/26/2030 Aug30 8/30/2030 Sep30 9/27/2030
Oct30 10/25/2030 Nov30 11/29/2030 Dec30 12/27/2030 Jan31 1/31/2031 Feb31 2/28/2031 Mar31 3/28/2031
Apr31 4/25/2031 May31 5/30/2031 Jun31 6/27/2031 Jul31 7/25/2031 Aug31 8/29/2031 Sep31 9/26/2031
Oct31 10/31/2031 Nov31 11/28/2031 Dec31 12/24/2031
"""
MONTHS = {date(2000, i, 1).strftime("%b"): i for i in range(1, 13)}


def _published() -> list[tuple[int, int, date]]:
    tokens = ICE_LTD.split()
    rows = []
    for label, ltd in zip(tokens[0::2], tokens[1::2], strict=True):
        m, d, y = (int(x) for x in ltd.split("/"))
        rows.append((2000 + int(label[3:]), MONTHS[label[:3]], date(y, m, d)))
    return rows


@pytest.mark.parametrize("spec", [ATW, NCF], ids=["API2", "Newcastle"])
def test_expiry_matches_ice_calendar(spec: object) -> None:
    published = _published()
    assert len(published) == 63
    for year, month, ltd in published:
        assert spec.contract(year, month).expiry == ltd, (year, month)  # type: ignore[attr-defined]


def test_holiday_shifts_are_in_the_published_set() -> None:
    expiries = {(y, m): d for y, m, d in _published()}
    assert expiries[(2026, 12)] == date(2026, 12, 24)  # Friday 25th is Christmas
    assert expiries[(2027, 3)] == date(2027, 3, 25)  # Friday 26th is Good Friday
    assert expiries[(2031, 12)] == date(2031, 12, 24)  # Friday 26th Boxing Day, Thursday 25th Christmas


def test_specs() -> None:
    for spec, name in [(ATW, "API2 Rotterdam Coal"), (NCF, "Newcastle Coal")]:
        assert spec.name.startswith(name)
        assert spec.exchange == "ICE Futures Europe"
        assert spec.size == 1_000
        assert spec.price_unit == "USD/tonne"
        assert spec.settlement == "financial"
        assert spec.commodity.unit == "tonne"
        assert SPECS[spec.root] is spec
    assert ATW.contract(2027, 3).code == "ATWH27"


def test_coal_at_6000_kcal_nar() -> None:
    # 6,000 kcal/kg x 4.1868 kJ/kcal = 25.1208 GJ/t; / 1.055056 GJ/MMBtu = 23.810 MMBtu/t.
    assert HEAT_CONTENT["coal_6000nar"][0] == pytest.approx(25.1208 / 1.055056, rel=1e-6)
    assert convert_price(100.0, "tonne", "MMBtu", "coal_6000nar") == pytest.approx(100 / 23.80993, rel=1e-5)


def test_dark_spread() -> None:
    # 60 - 10.5 x 2.5 - 4 - 20 x 0.95 = 10.75 $/MWh
    assert dark_spread(60.0, 2.5, 10.5, vom=4.0, carbon=20.0, emission_rate=0.95) == pytest.approx(10.75)
    assert dark_spread(60.0, 2.5, 10.5) == spark_spread(60.0, 2.5, 10.5)


def _receipts(start: date = date(2024, 1, 1), end: date = date(2024, 12, 31), **kw: object) -> pl.DataFrame:
    raw = {"2024": (FIXTURES / "eia923_2024_subset.xlsx").read_bytes()}
    out = fetcher("fuel_receipts", "eia").transform(raw, FuelReceiptsQuery(start, end, **kw))  # type: ignore[arg-type]
    return validate(out, "fuel_receipts")


def test_fuel_receipts_parse() -> None:
    barry = _receipts().filter((pl.col("plant_id") == 3) & (pl.col("month") == date(2024, 1, 1)))
    coal = barry.filter(pl.col("fuel_group") == "Coal").row(0, named=True)
    assert coal["plant_name"] == "Barry"
    assert coal["state"] == "AL"
    assert coal["balancing_authority"] == "SOCO"
    assert coal["energy_source"] == "BIT"
    assert coal["quantity"] == 65_880  # short tons
    assert coal["heat_content"] == pytest.approx(20.31)  # MMBtu per ton
    assert coal["price"] == pytest.approx(5.48)  # 548 cents/MMBtu
    assert coal["unit"] == "USD/MMBtu"
    assert coal["currency"] == "USD"
    # January data is public by 1 April (EIA releases monthly survey data about two months on).
    assert coal["available_utc"] == datetime(2024, 4, 1, 4, tzinfo=UTC)
    gas = barry.filter(pl.col("fuel_group") == "Natural Gas").sort("quantity")
    assert gas["quantity"].to_list() == [679_779, 6_759_960]
    assert gas["price"].to_list() == pytest.approx([3.738, 3.76])


def test_withheld_costs_are_null_not_dropped() -> None:
    ny = _receipts().filter(pl.col("balancing_authority") == "NYIS")
    assert ny.height == 866
    assert ny["price"].null_count() == 571  # merchant plants' costs are withheld ('.')
    january = ny.filter((pl.col("plant_id") == 2480) & (pl.col("month") == date(2024, 1, 1)))
    danskammer = january.row(0, named=True)
    assert danskammer["price"] is None
    assert danskammer["heat_content"] == pytest.approx(5.77)


def test_query_filters() -> None:
    gas = ["Natural Gas"]
    out = _receipts(date(2024, 3, 1), date(2024, 4, 30), balancing_authorities=["SOCO"], fuel_groups=gas)
    assert set(out["balancing_authority"]) == {"SOCO"}
    assert set(out["fuel_group"]) == {"Natural Gas"}
    assert set(out["month"]) == {date(2024, 3, 1), date(2024, 4, 1)}


def test_delivered_cost_is_mmbtu_weighted_over_reported_costs() -> None:
    cost = delivered_fuel_cost(_receipts(), by=("balancing_authority", "fuel_group"))
    ny_gas = cost.filter(
        (pl.col("balancing_authority") == "NYIS") & (pl.col("fuel_group") == "Natural Gas")
    ).sort("month")
    # Computed independently from EIA's original file (reported rows only).
    assert ny_gas["price"][:3].to_list() == pytest.approx([5.908074, 3.273513, 1.837957], rel=1e-6)
    assert ny_gas["mmbtu"][0] == pytest.approx(8.9707e6, rel=1e-4)
    by_hand = pl.DataFrame(
        {
            "month": [date(2024, 1, 1)] * 3,
            "fuel_group": ["Coal"] * 3,
            "quantity": [100.0, 300.0, 50.0],
            "heat_content": [20.0, 20.0, 20.0],
            "price": [2.0, 3.0, None],
        }
    )
    out = delivered_fuel_cost(by_hand, by=("fuel_group",)).row(0, named=True)
    assert out["price"] == pytest.approx((2 * 2000 + 3 * 6000) / 8000)
    assert out["mmbtu"] == pytest.approx(8000)


def test_eia_soft_404_html_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """EIA serves an HTML page with status 200 for a missing file; the next URL must be tried."""
    import io
    import zipfile

    from commoditiesq.data import http
    from commoditiesq.data.fetchers import eia923

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("EIA923_Schedules_2_3_4_5_M_12_2024_Final.xlsx", b"workbook")
    current, archive = (u.format(year=2024) for u in eia923.URLS)
    pages = {current: b"<html>not found</html>", archive: buf.getvalue()}
    monkeypatch.setattr(http, "get", lambda url, **_: pages.get(url))
    assert eia923.download(2024) == b"workbook"
    assert eia923.download(1999) is None
