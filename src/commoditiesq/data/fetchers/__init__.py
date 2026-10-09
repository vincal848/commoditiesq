"""Vendor fetchers. Importing this package registers every fetcher."""

from . import carb, cftc, eia, eia860, eia923, fred, gridstatus, noaa, noaa_cpc, open_meteo, rggi

__all__ = [
    "carb",
    "cftc",
    "eia",
    "eia860",
    "eia923",
    "fred",
    "gridstatus",
    "noaa",
    "noaa_cpc",
    "open_meteo",
    "rggi",
]
