"""Vendor fetchers. Importing this package registers every fetcher."""

from . import (
    carb,
    cftc,
    datastream,
    eia,
    eia860,
    eia923,
    energy_charts,
    fred,
    gridstatus,
    noaa,
    noaa_cpc,
    open_meteo,
    rggi,
)

__all__ = [
    "carb",
    "cftc",
    "datastream",
    "eia",
    "eia860",
    "eia923",
    "energy_charts",
    "fred",
    "gridstatus",
    "noaa",
    "noaa_cpc",
    "open_meteo",
    "rggi",
]
