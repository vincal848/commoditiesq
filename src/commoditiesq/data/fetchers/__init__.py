"""Vendor fetchers. Importing this package registers every fetcher."""

from . import cftc, eia, eia860, eia923, fred, gridstatus, noaa, noaa_cpc, open_meteo, rggi

__all__ = ["cftc", "eia", "eia860", "eia923", "fred", "gridstatus", "noaa", "noaa_cpc", "open_meteo", "rggi"]
