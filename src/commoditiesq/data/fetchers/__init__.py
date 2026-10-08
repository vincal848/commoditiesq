"""Vendor fetchers. Importing this package registers every fetcher."""

from . import cftc, fred, noaa, open_meteo

__all__ = ["cftc", "fred", "noaa", "open_meteo"]
