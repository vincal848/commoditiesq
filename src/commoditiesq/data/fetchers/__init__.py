"""Vendor fetchers. Importing this package registers every fetcher."""

from . import cftc, eia, fred, gridstatus, noaa, noaa_cpc, open_meteo, rggi

__all__ = ["cftc", "eia", "fred", "gridstatus", "noaa", "noaa_cpc", "open_meteo", "rggi"]
