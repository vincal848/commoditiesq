"""European gas, power and carbon: ICE expiries, EU power blocks, keyless day-ahead prices.

Goals:
- TTF, NBP, EUA and German power month futures expire on ICE's published last trading days for every
  listed month (UK business days for gas, the chained holiday rule for EUAs, ICE Endex for power);
- EU base and peak blocks count hours correctly through a DST change, and peak includes holidays;
- Energy-Charts day-ahead prices parse to the power_lmp schema at their native 15-minute resolution,
  stamped at the auction result time, and only for zones whose data is CC BY 4.0.
"""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import PowerLmpQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.instruments.calendars import UK
from commoditiesq.instruments.power import BIDDING_ZONES
from commoditiesq.instruments.products import EUA, GAB, NBP, SPECS, TFM

FIXTURES = Path(__file__).parent / "fixtures"
MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}  # fmt: skip

# ICE expiry pages, retrieved Oct 2026: Dutch TTF Gas (27996665; UK NBP, product 910, lists the same
# dates for Nov26-Sep33), EUA Futures (197), German Power Financial Base (57609948).
TTF_LTD = """
Nov26 10/29/2026 Dec26 11/27/2026 Jan27 12/30/2026 Feb27 1/28/2027 Mar27 2/25/2027 Apr27 3/30/2027
May27 4/29/2027 Jun27 5/27/2027 Jul27 6/29/2027 Aug27 7/29/2027 Sep27 8/27/2027 Oct27 9/29/2027
Nov27 10/28/2027 Dec27 11/29/2027 Jan28 12/30/2027 Feb28 1/28/2028 Mar28 2/28/2028 Apr28 3/30/2028
May28 4/27/2028 Jun28 5/30/2028 Jul28 6/29/2028 Aug28 7/28/2028 Sep28 8/30/2028 Oct28 9/28/2028
Nov28 10/30/2028 Dec28 11/29/2028 Jan29 12/28/2028 Feb29 1/30/2029 Mar29 2/27/2029 Apr29 3/28/2029
May29 4/27/2029 Jun29 5/30/2029 Jul29 6/28/2029 Aug29 7/30/2029 Sep29 8/30/2029 Oct29 9/27/2029
Nov29 10/30/2029 Dec29 11/29/2029 Jan30 12/28/2029 Feb30 1/30/2030 Mar30 2/27/2030 Apr30 3/28/2030
May30 4/29/2030 Jun30 5/30/2030 Jul30 6/27/2030 Aug30 7/30/2030 Sep30 8/29/2030 Oct30 9/27/2030
Nov30 10/30/2030 Dec30 11/28/2030 Jan31 12/30/2030 Feb31 1/30/2031 Mar31 2/27/2031 Apr31 3/28/2031
May31 4/29/2031 Jun31 5/29/2031 Jul31 6/27/2031 Aug31 7/30/2031 Sep31 8/28/2031 Oct31 9/29/2031
Nov31 10/30/2031 Dec31 11/27/2031 Jan32 12/30/2031 Feb32 1/29/2032 Mar32 2/26/2032 Apr32 3/30/2032
May32 4/29/2032 Jun32 5/27/2032 Jul32 6/29/2032 Aug32 7/29/2032 Sep32 8/27/2032 Oct32 9/29/2032
Nov32 10/28/2032 Dec32 11/29/2032 Jan33 12/30/2032 Feb33 1/28/2033 Mar33 2/25/2033 Apr33 3/30/2033
May33 4/28/2033 Jun33 5/27/2033 Jul33 6/29/2033 Aug33 7/28/2033 Sep33 8/30/2033 Oct33 9/29/2033
Nov33 10/28/2033 Dec33 11/29/2033 Jan34 12/29/2033 Feb34 1/30/2034 Mar34 2/27/2034 Apr34 3/30/2034
May34 4/27/2034 Jun34 5/30/2034 Jul34 6/29/2034 Aug34 7/28/2034 Sep34 8/30/2034 Oct34 9/28/2034
Nov34 10/30/2034 Dec34 11/29/2034 Jan35 12/28/2034 Feb35 1/30/2035 Mar35 2/27/2035 Apr35 3/29/2035
May35 4/27/2035 Jun35 5/30/2035 Jul35 6/28/2035 Aug35 7/30/2035 Sep35 8/30/2035 Oct35 9/27/2035
Nov35 10/30/2035 Dec35 11/29/2035 Jan36 12/28/2035 Feb36 1/30/2036 Mar36 2/28/2036 Apr36 3/28/2036
May36 4/29/2036 Jun36 5/29/2036 Jul36 6/27/2036 Aug36 7/30/2036 Sep36 8/28/2036 Oct36 9/29/2036
Nov36 10/30/2036 Dec36 11/27/2036 Jan37 12/30/2036 Feb37 1/29/2037 Mar37 2/26/2037 Apr37 3/30/2037
May37 4/29/2037 Jun37 5/28/2037 Jul37 6/29/2037 Aug37 7/30/2037 Sep37 8/27/2037 Oct37 9/29/2037
Nov37 10/29/2037 Dec37 11/27/2037
"""
EUA_LTD = """
Oct26 10/26/2026 Nov26 11/30/2026 Dec26 12/14/2026 Mar27 3/15/2027 Jun27 6/28/2027 Aug27 8/23/2027
Sep27 9/27/2027 Dec27 12/20/2027 Mar28 3/27/2028 Jun28 6/26/2028 Aug28 8/21/2028 Sep28 9/25/2028
Dec28 12/18/2028 Aug29 8/20/2029 Dec29 12/17/2029 Dec30 12/16/2030 Dec31 12/15/2031 Dec32 12/20/2032
"""
GAB_LTD = """
Oct26 10/30/2026 Nov26 11/27/2026 Dec26 12/30/2026 Jan27 1/29/2027 Feb27 2/26/2027 Mar27 3/30/2027
Apr27 4/29/2027 May27 5/28/2027 Jun27 6/29/2027 Jul27 7/30/2027 Aug27 8/30/2027 Sep27 9/29/2027
Oct27 10/29/2027 Nov27 11/29/2027 Dec27 12/30/2027 Jan28 1/28/2028 Feb28 2/28/2028 Mar28 3/30/2028
Apr28 4/28/2028 May28 5/30/2028 Jun28 6/29/2028 Jul28 7/28/2028 Aug28 8/30/2028 Sep28 9/29/2028
Oct28 10/30/2028 Nov28 11/29/2028 Dec28 12/29/2028 Jan29 1/30/2029 Feb29 2/27/2029 Mar29 3/29/2029
Apr29 4/27/2029 May29 5/30/2029 Jun29 6/29/2029 Jul29 7/30/2029 Aug29 8/30/2029 Sep29 9/28/2029
Oct29 10/30/2029 Nov29 11/29/2029 Dec29 12/28/2029 Jan30 1/30/2030 Feb30 2/27/2030 Mar30 3/29/2030
Apr30 4/29/2030 May30 5/30/2030 Jun30 6/28/2030 Jul30 7/30/2030 Aug30 8/30/2030 Sep30 9/27/2030
Oct30 10/30/2030 Nov30 11/29/2030 Dec30 12/30/2030 Jan31 1/30/2031 Feb31 2/27/2031 Mar31 3/28/2031
Apr31 4/29/2031 May31 5/30/2031 Jun31 6/27/2031 Jul31 7/30/2031 Aug31 8/29/2031 Sep31 9/29/2031
Oct31 10/30/2031 Nov31 11/28/2031 Dec31 12/30/2031 Jan32 1/30/2032 Feb32 2/27/2032 Mar32 3/30/2032
Apr32 4/29/2032 May32 5/28/2032 Jun32 6/29/2032 Jul32 7/30/2032 Aug32 8/30/2032 Sep32 9/29/2032
Oct32 10/29/2032 Nov32 11/29/2032 Dec32 12/30/2032 Jan33 1/28/2033 Feb33 2/25/2033 Mar33 3/30/2033
Apr33 4/29/2033 May33 5/30/2033 Jun33 6/29/2033 Jul33 7/29/2033 Aug33 8/30/2033 Sep33 9/29/2033
Oct33 10/28/2033 Nov33 11/29/2033 Dec33 12/30/2033 Jan34 1/30/2034 Feb34 2/27/2034 Mar34 3/30/2034
Apr34 4/28/2034 May34 5/30/2034 Jun34 6/29/2034 Jul34 7/28/2034 Aug34 8/30/2034 Sep34 9/29/2034
Oct34 10/30/2034 Nov34 11/29/2034 Dec34 12/29/2034 Jan35 1/30/2035 Feb35 2/27/2035 Mar35 3/30/2035
Apr35 4/27/2035 May35 5/30/2035 Jun35 6/29/2035 Jul35 7/30/2035 Aug35 8/30/2035 Sep35 9/28/2035
Oct35 10/30/2035 Nov35 11/29/2035 Dec35 12/28/2035 Jan36 1/30/2036 Feb36 2/28/2036 Mar36 3/28/2036
Apr36 4/29/2036 May36 5/30/2036 Jun36 6/27/2036 Jul36 7/30/2036 Aug36 8/29/2036 Sep36 9/29/2036
Oct36 10/30/2036 Nov36 11/28/2036
"""


def _published(table: str) -> list[tuple[int, int, date]]:
    tokens = table.split()
    rows = []
    for label, ltd in zip(tokens[0::2], tokens[1::2], strict=True):
        m, d, y = (int(x) for x in ltd.split("/"))
        rows.append((2000 + int(label[3:]), MONTHS[label[:3]], date(y, m, d)))
    return rows


@pytest.mark.parametrize(
    ("spec", "table", "count"),
    [(TFM, TTF_LTD, 134), (NBP, TTF_LTD, 83), (EUA, EUA_LTD, 18), (GAB, GAB_LTD, 122)],
    ids=["TTF", "NBP", "EUA", "German power"],
)
def test_expiries_match_ice(spec: object, table: str, count: int) -> None:
    rows = _published(table)[:count]
    assert len(rows) == count
    for year, month, ltd in rows:
        assert spec.contract(year, month).expiry == ltd, (year, month)  # type: ignore[attr-defined]


def test_uk_calendar_has_bank_holidays_and_substitutes() -> None:
    assert not UK.is_business_day(date(2027, 3, 29))  # Easter Monday
    assert not UK.is_business_day(date(2027, 5, 3))  # early May bank holiday
    assert not UK.is_business_day(date(2026, 12, 28))  # Boxing Day (Saturday) observed Monday
    assert UK.is_business_day(date(2026, 12, 29))


def test_eua_holiday_rule_steps_back_mondays() -> None:
    # Last Monday 28 Dec 2026 is a bank holiday; Monday 21st has Christmas in the following four days.
    assert EUA.contract(2026, 12).expiry == date(2026, 12, 14)
    # Easter Monday 29 Mar 2027 is the last Monday; Good Friday falls in the four days after the 22nd.
    assert EUA.contract(2027, 3).expiry == date(2027, 3, 15)


def test_specs() -> None:
    assert (TFM.exchange, TFM.price_unit, TFM.settlement) == ("ICE Endex", "EUR/MWh", "physical")
    assert (NBP.exchange, NBP.price_unit, NBP.size) == ("ICE Futures Europe", "GBp/therm", 1_000)
    assert (EUA.price_unit, EUA.size, EUA.commodity.unit) == ("EUR/tonne", 1_000, "tonne CO2")
    assert (GAB.price_unit, GAB.settlement) == ("EUR/MWh", "financial")
    for spec in (TFM, NBP, EUA, GAB):
        assert SPECS[spec.root] is spec


def _hours(zone: str, start: date, end: date) -> pl.Series:
    tz = BIDDING_ZONES[zone].tz
    first = datetime(start.year, start.month, start.day)
    last = datetime(end.year, end.month, end.day) + timedelta(days=1)
    utc = pl.datetime_range(
        pl.lit(first).dt.replace_time_zone(tz).dt.convert_time_zone("UTC"),
        pl.lit(last).dt.replace_time_zone(tz).dt.convert_time_zone("UTC"),
        "1h",
        closed="left",
        eager=True,
    )
    return utc.dt.convert_time_zone(tz)


def test_eu_blocks_through_dst() -> None:
    de = BIDDING_ZONES["DE-LU"]
    october = _hours("DE-LU", date(2026, 10, 1), date(2026, 10, 31))
    assert october.len() == 745  # clocks go back on 25 October
    assert int(de.peak.mask(october).sum()) == 22 * 12  # 22 weekdays, 08:00-20:00
    assert int(de.offpeak.mask(october).sum()) == 745 - 264
    christmas = _hours("DE-LU", date(2026, 12, 25), date(2026, 12, 25))  # a Friday holiday
    assert int(de.peak.mask(christmas).sum()) == 12  # EEX peak includes public holidays
    first_peak = christmas.filter(pl.Series(de.peak.mask(christmas)))[0]
    assert (first_peak.hour, first_peak.minute) == (8, 0)
    assert BIDDING_ZONES["FR"].tz == "Europe/Paris"


def _energy_charts(zone: str) -> pl.DataFrame:
    raw = {zone: (FIXTURES / f"energy_charts_{zone}_2026-09-28.json").read_bytes()}
    q = PowerLmpQuery(date(2026, 9, 28), date(2026, 10, 4), iso=zone)
    return validate(fetcher("power_lmp", "energy_charts").transform(raw, q), "power_lmp")


def test_energy_charts_day_ahead() -> None:
    de = _energy_charts("DE-LU")
    assert de.height == 7 * 96
    first = de.row(0, named=True)
    assert first["ts_utc"] == datetime(2026, 9, 27, 22, tzinfo=UTC)  # local midnight, 28 September
    assert (first["iso"], first["node"], first["market"]) == ("DE-LU", "DE-LU", "DA")
    assert first["interval_minutes"] == 15
    assert first["lmp"] == 150.75
    assert first["energy"] == 150.75
    assert first["congestion"] is None
    assert (first["unit"], first["currency"]) == ("EUR/MWh", "EUR")
    # The auction for 28 September clears and publishes on the 27th, by 13:00 Berlin time.
    assert first["available_utc"] == datetime(2026, 9, 27, 11, tzinfo=UTC)
    assert de["lmp"].mean() == pytest.approx(176.4206398809524)
    assert _energy_charts("FR")["lmp"][0] == 162.9


def test_energy_charts_refuses_zones_without_an_open_licence() -> None:
    q = PowerLmpQuery(date(2026, 9, 28), date(2026, 10, 4), iso="ES")
    with pytest.raises(ValueError, match="CC BY"):
        fetcher("power_lmp", "energy_charts").extract(q)
