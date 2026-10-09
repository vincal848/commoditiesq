"""Power delivery blocks, NERC holidays and ISO definitions.

Blocks are defined in hours ending (HE1 = 00:00-01:00) in the ISO's local
prevailing time. Peak excludes NERC holidays; those hours fall into the
weekend/holiday wrap instead.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache

import numpy as np
import numpy.typing as npt
import polars as pl

BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]
# (weekday 0=Mon..6=Sun, hour ending 1..24, is NERC holiday) -> in block
BlockRule = Callable[[IntArray, IntArray, BoolArray], BoolArray]


@cache
def nerc_holidays(year: int) -> frozenset[date]:
    """NERC off-peak holidays. Sunday holidays move to Monday; Saturday ones are not observed."""
    days = [
        date(year, 1, 1),
        _nth_weekday(year, 5, 0, -1),  # Memorial Day: last Monday of May
        date(year, 7, 4),
        _nth_weekday(year, 9, 0, 1),  # Labor Day: first Monday of September
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving: fourth Thursday of November
        date(year, 12, 25),
    ]
    observed = {d + timedelta(days=1) if d.weekday() == 6 else d for d in days}
    return frozenset(d for d in observed if d.weekday() != 5)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th `weekday` of the month (n = -1 for the last)."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    nxt = date(year + month // 12, month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


@dataclass(frozen=True, eq=False)
class Block:
    name: str
    rule: BlockRule

    def mask(self, local_times: pl.Series) -> BoolArray:
        """Which of these tz-aware local timestamps (interval starts) fall in the block."""
        weekday = (local_times.dt.weekday() - 1).to_numpy().astype(np.int64)
        hour_ending = (local_times.dt.hour() + 1).to_numpy().astype(np.int64)
        days = local_times.dt.date()
        hols = sorted(set().union(*(nerc_holidays(y) for y in days.dt.year().unique().to_list())))
        holiday = days.is_in(hols).to_numpy()
        return np.asarray(self.rule(weekday, hour_ending, holiday), dtype=np.bool_)


def _day16(h: IntArray) -> BoolArray:
    return (h >= 7) & (h <= 22)


PEAK_5X16 = Block("5x16", lambda w, h, x: (w < 5) & _day16(h) & ~x)
PEAK_6X16 = Block("6x16", lambda w, h, x: (w < 6) & _day16(h) & ~x)  # Western peak, Mon-Sat
WRAP_2X16 = Block("2x16", lambda w, h, x: ((w >= 5) | x) & _day16(h))
NIGHT_7X8 = Block("7x8", lambda w, h, x: ~_day16(h))
ATC_7X24 = Block("7x24", lambda w, h, x: np.ones_like(h, dtype=np.bool_))
OFFPEAK_EAST = Block("off-peak (2x16 + 7x8)", lambda w, h, x: ~PEAK_5X16.rule(w, h, x))
# MISO Indiana Hub (ICE): HE 0800-2300 Eastern Prevailing Time, Mon-Fri excluding NERC holidays.
PEAK_MISO = Block("5x16 HE8-23", lambda w, h, x: (w < 5) & (h >= 8) & (h <= 23) & ~x)
OFFPEAK_MISO = Block("off-peak (not 5x16 HE8-23)", lambda w, h, x: ~PEAK_MISO.rule(w, h, x))
OFFPEAK_WEST = Block("off-peak (not 6x16)", lambda w, h, x: ~PEAK_6X16.rule(w, h, x))
# EEX/ICE Endex: peak is Monday-Friday 08:00-20:00 local time, public holidays included.
PEAK_EU = Block("peak 08-20", lambda w, h, x: (w < 5) & (h >= 9) & (h <= 20))
OFFPEAK_EU = Block("off-peak (not 08-20 weekdays)", lambda w, h, x: ~PEAK_EU.rule(w, h, x))


@dataclass(frozen=True)
class Iso:
    name: str
    tz: str  # local prevailing time used for block definitions
    peak: Block
    offpeak: Block


# Block hours follow the ISO's traded hub contracts (ICE specs). MISO's market clock
# runs on EST year-round, but its peak block is defined in Eastern Prevailing Time.
ISOS: dict[str, Iso] = {
    "NYISO": Iso("NYISO", "America/New_York", PEAK_5X16, OFFPEAK_EAST),
    "PJM": Iso("PJM", "America/New_York", PEAK_5X16, OFFPEAK_EAST),
    "ISONE": Iso("ISONE", "America/New_York", PEAK_5X16, OFFPEAK_EAST),
    "ERCOT": Iso("ERCOT", "America/Chicago", PEAK_5X16, OFFPEAK_EAST),
    "CAISO": Iso("CAISO", "America/Los_Angeles", PEAK_6X16, OFFPEAK_WEST),
    "MISO": Iso("MISO", "America/New_York", PEAK_MISO, OFFPEAK_MISO),
    "SPP": Iso("SPP", "America/Chicago", PEAK_5X16, OFFPEAK_EAST),
}


# European day-ahead bidding zones (EU base = 7x24).
BIDDING_ZONES: dict[str, Iso] = {
    "DE-LU": Iso("DE-LU", "Europe/Berlin", PEAK_EU, OFFPEAK_EU),
    "FR": Iso("FR", "Europe/Paris", PEAK_EU, OFFPEAK_EU),
    "NL": Iso("NL", "Europe/Amsterdam", PEAK_EU, OFFPEAK_EU),
    "BE": Iso("BE", "Europe/Brussels", PEAK_EU, OFFPEAK_EU),
    "AT": Iso("AT", "Europe/Vienna", PEAK_EU, OFFPEAK_EU),
}


@dataclass(frozen=True)
class PowerHub:
    """A priced location: an ISO plus a hub, zone or node name (e.g. PJM West Hub, NYISO Zone J)."""

    iso: Iso
    name: str
