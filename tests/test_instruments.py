from datetime import date, datetime

import numpy as np
import polars as pl
import pytest

from commoditiesq.instruments import (
    ATC_7X24,
    BZ,
    CL,
    CME,
    HO,
    ISOS,
    NG,
    NIGHT_7X8,
    OFFPEAK_EAST,
    PEAK_5X16,
    PEAK_6X16,
    RB,
    WRAP_2X16,
    ContractSpec,
    nerc_holidays,
)

# --- expiries against published exchange calendars ------------------------------

# CME WTI, carried over from wt-oil (each one checked against CME's published calendar).
CL_PUBLISHED = [
    (2019, 12, date(2019, 11, 20)),  # 25 Nov 2019 a business day -> 3 back
    (2020, 5, date(2020, 4, 21)),  # 25 Apr 2020 a Saturday -> 4 back
    (2020, 6, date(2020, 5, 19)),  # 25 May 2020 Memorial Day -> 4 back
    (2021, 1, date(2020, 12, 21)),
    (2022, 3, date(2022, 2, 22)),
    (2023, 7, date(2023, 6, 20)),
    (2024, 1, date(2023, 12, 19)),  # 25 Dec 2023 Christmas -> 4 back
    (2024, 6, date(2024, 5, 21)),
]

# CME Henry Hub Last Day Financial calendar, which expires with NG futures.
NG_PUBLISHED = [
    (2025, 4, date(2025, 3, 27)),
    (2025, 5, date(2025, 4, 28)),
    (2025, 6, date(2025, 5, 28)),
    (2025, 7, date(2025, 6, 26)),
    (2025, 8, date(2025, 7, 29)),
    (2025, 9, date(2025, 8, 27)),
    (2025, 10, date(2025, 9, 26)),
    (2025, 11, date(2025, 10, 29)),
    (2025, 12, date(2025, 11, 25)),  # Thanksgiving 27 Nov skipped
    (2026, 1, date(2025, 12, 29)),
    (2026, 2, date(2026, 1, 28)),
    (2026, 3, date(2026, 2, 25)),
]

# ICE Brent Crude Futures expiry table (ice.com/products/219).
BZ_PUBLISHED = [
    (2026, 9, date(2026, 7, 31)),
    (2026, 12, date(2026, 10, 30)),
    (2027, 2, date(2026, 12, 30)),  # 31 Dec is the business day before New Year -> back one
    (2028, 6, date(2028, 4, 28)),
    (2029, 2, date(2028, 12, 28)),
    (2029, 5, date(2029, 3, 29)),  # Good Friday 30 Mar 2029
    (2032, 3, date(2032, 1, 30)),
    (2034, 2, date(2033, 12, 29)),
    (2036, 2, date(2035, 12, 28)),
]

# NYMEX HO and RB: derived from CME's rule text (last business day of the prior
# month), not from a published table; CME's calendar pages could not be fetched.
PRODUCTS_FROM_RULE = [
    (HO, 2024, 4, date(2024, 3, 28)),  # Good Friday 29 Mar 2024
    (RB, 2024, 12, date(2024, 11, 29)),
    (HO, 2026, 6, date(2026, 5, 29)),  # 30-31 May a weekend
    (RB, 2027, 1, date(2026, 12, 31)),
]


# ICE Brent before the March 2016 contract: the business day before the 15th calendar
# day before the delivery month (moved back to a business day first). Derived from
# the rule text; February 2016's 14 January 2016 is the switch-over case.
BZ_OLD_RULE = [
    (2016, 2, date(2016, 1, 14)),  # 15th day back is Sunday 17 Jan -> Fri 15 -> Thu 14
    (2015, 9, date(2015, 8, 14)),  # Mon 17 Aug is a business day -> Fri 14
    (2016, 3, date(2016, 1, 29)),  # first contract under the new rule
]


@pytest.mark.parametrize(("year", "month", "expected"), BZ_OLD_RULE)
def test_bz_expiry_before_2016_rule_change(year: int, month: int, expected: date) -> None:
    assert BZ.contract(year, month).expiry == expected


@pytest.mark.parametrize(("year", "month", "expected"), CL_PUBLISHED)
def test_cl_expiry(year: int, month: int, expected: date) -> None:
    assert CL.contract(year, month).expiry == expected


@pytest.mark.parametrize(("year", "month", "expected"), NG_PUBLISHED)
def test_ng_expiry(year: int, month: int, expected: date) -> None:
    assert NG.contract(year, month).expiry == expected


@pytest.mark.parametrize(("year", "month", "expected"), BZ_PUBLISHED)
def test_bz_expiry(year: int, month: int, expected: date) -> None:
    assert BZ.contract(year, month).expiry == expected


@pytest.mark.parametrize(("spec", "year", "month", "expected"), PRODUCTS_FROM_RULE)
def test_ho_rb_expiry(spec: ContractSpec, year: int, month: int, expected: date) -> None:
    assert spec.contract(year, month).expiry == expected


def test_cme_calendar_is_exchange_not_federal() -> None:
    assert not CME.is_business_day(date(2024, 3, 29))  # Good Friday: closed
    assert CME.is_business_day(date(2024, 10, 14))  # Columbus Day: open
    assert CME.is_business_day(date(2024, 11, 11))  # Veterans Day: open


# --- contracts --------------------------------------------------------------------


def test_contract_code_and_delivery() -> None:
    c = CL.contract(2026, 12)
    assert c.code == "CLZ26"
    assert (c.delivery_start, c.delivery_end) == (date(2026, 12, 1), date(2026, 12, 31))
    with pytest.raises(ValueError, match="month"):
        CL.contract(2026, 13)


def test_active_contracts_roll_the_day_after_expiry() -> None:
    # CLX26 expires 20 Oct 2026 (the 25th is a Sunday -> 4 business days back).
    assert [c.code for c in CL.active(date(2026, 10, 8), 3)] == ["CLX26", "CLZ26", "CLF27"]
    assert CL.active(date(2026, 10, 20), 1)[0].code == "CLX26"
    assert CL.active(date(2026, 10, 21), 1)[0].code == "CLZ26"


# --- power ------------------------------------------------------------------------


def _hours(year: int, month: int, tz: str = "America/New_York") -> pl.Series:
    nxt = (year + month // 12, month % 12 + 1)
    return pl.datetime_range(
        datetime(year, month, 1), datetime(*nxt, 1), "1h", closed="left", time_zone=tz, eager=True
    )


def test_nerc_holiday_observance() -> None:
    assert date(2022, 12, 26) in nerc_holidays(2022)  # Christmas on Sunday -> Monday
    assert date(2022, 12, 25) not in nerc_holidays(2022)
    hol26 = nerc_holidays(2026)
    # 4 Jul 2026 is a Saturday: not observed on either day.
    assert date(2026, 7, 4) not in hol26
    assert date(2026, 7, 3) not in hol26
    assert {date(2026, 5, 25), date(2026, 9, 7), date(2026, 11, 26)} <= hol26


def test_block_hour_counts() -> None:
    # Jan 2026: 22 weekdays minus New Year's Day = 21 peak days.
    assert PEAK_5X16.mask(_hours(2026, 1)).sum() == 21 * 16
    # DST: March loses an hour, November gains one.
    assert ATC_7X24.mask(_hours(2026, 3)).sum() == 31 * 24 - 1
    assert ATC_7X24.mask(_hours(2026, 11)).sum() == 30 * 24 + 1
    # Western peak includes Saturdays: Jan 2026 has 5 of them.
    assert PEAK_6X16.mask(_hours(2026, 1, "America/Los_Angeles")).sum() == (21 + 5) * 16


def test_blocks_partition_the_month() -> None:
    h = _hours(2026, 11)
    peak, off, wrap, night = (b.mask(h) for b in (PEAK_5X16, OFFPEAK_EAST, WRAP_2X16, NIGHT_7X8))
    assert np.all(peak ^ off)
    assert not np.any(wrap & night)
    assert np.array_equal(wrap | night, off)


# --- MISO and SPP (ICE contract specs: MISO Indiana Hub peak HE 0800-2300 EPT;
#     SPP South Hub peak HE 0700-2200 CPT; both Mon-Fri excluding NERC holidays) ---


def test_miso_peak_is_he8_to_he23_eastern_prevailing() -> None:
    miso = ISOS["MISO"]
    assert miso.tz == "America/New_York"
    july = _hours(2026, 7)  # 4 July is a Saturday: no weekday holiday
    assert miso.peak.mask(july).sum() == 23 * 16
    one_weekday = pl.datetime_range(
        datetime(2026, 7, 15), datetime(2026, 7, 16), "1h", closed="left", time_zone=miso.tz, eager=True
    )
    in_miso = miso.peak.mask(one_weekday)
    in_5x16 = PEAK_5X16.mask(one_weekday)
    assert in_miso[22]  # 22:00-23:00 is HE23: MISO peak...
    assert not in_5x16[22]  # ...but not standard 5x16
    assert in_5x16[6]  # 06:00-07:00 is HE7: standard 5x16...
    assert not in_miso[6]  # ...but not MISO peak
    assert np.all(miso.peak.mask(july) ^ miso.offpeak.mask(july))


def test_spp_peak_is_standard_5x16_central() -> None:
    spp = ISOS["SPP"]
    assert spp.tz == "America/Chicago"
    july = _hours(2026, 7, "America/Chicago")
    assert spp.peak.mask(july).sum() == 23 * 16
    assert np.array_equal(spp.peak.mask(july), PEAK_5X16.mask(july))


# Metals, grains and softs: expiries derived from the exchanges' rule text (CME gold fact card,
# COMEX and CBOT rulebooks, ICE product pages), as listed in instruments/metals_ags.py.
METALS_AGS_FROM_RULE = [
    ("GC", 2025, 12, date(2025, 12, 29)),  # third last business day: 31, 30, 29 December
    ("HG", 2026, 3, date(2026, 3, 27)),  # 31 (Tue), 30, 27 (Fri)
    ("SI", 2026, 5, date(2026, 5, 27)),  # 29, 28, 27 (Memorial Day the 25th)
    ("CA", 2026, 3, date(2026, 3, 16)),  # two London business days before Wednesday 18 March
    ("ZC", 2025, 12, date(2025, 12, 12)),  # the 15th is a Monday: the business day before
    ("ZS", 2026, 11, date(2026, 11, 13)),
    ("ZW", 2026, 3, date(2026, 3, 13)),
    ("SB", 2026, 3, date(2026, 2, 27)),  # last business day of February
    ("KC", 2026, 3, date(2026, 3, 19)),  # last notice 7 business days before the 31st (the 20th), minus one
    ("CC", 2026, 3, date(2026, 3, 16)),  # last notice 10 business days before the 31st (the 17th), minus one
]


@pytest.mark.parametrize(("root", "year", "month", "expected"), METALS_AGS_FROM_RULE)
def test_metals_and_ags_expiries(root: str, year: int, month: int, expected: date) -> None:
    from commoditiesq.instruments import SPECS

    assert SPECS[root].contract(year, month).expiry == expected


def test_listed_months_point_values_and_currencies() -> None:
    from commoditiesq.instruments import NBP, SB, ZC

    assert [c.code for c in ZC.active(date(2026, 4, 1), 3)] == ["ZCK26", "ZCN26", "ZCU26"]  # no April or June
    with pytest.raises(ValueError, match="lists no month 4"):
        ZC.contract(2026, 4)
    assert (ZC.point_value, ZC.currency) == (50.0, "USD")  # 5,000 bu in cents: $50 per cent
    assert SB.point_value == 1_120.0  # 112,000 lb in cents
    assert (NBP.point_value, NBP.currency) == (10.0, "GBP")  # 1,000 therms in pence
    assert (CL.point_value, CL.currency) == (1_000, "USD")
