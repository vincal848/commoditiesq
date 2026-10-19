"""Weather analytics: degree days, regional weighting, normals, forecast revisions and weather
derivatives (HDD, CDD and CAT futures and options)."""

from .degree_days import Region, daily_degree_days
from .derivatives import (
    CME_EU_TICK,
    CME_US_TICK,
    TemperatureModel,
    WeatherFuture,
    WeatherIndex,
    WeatherOption,
    burn,
    burn_price,
    monthly,
    strip,
)
from .forecast import ensemble_summary, revisions
from .normals import normals, vs_normal

__all__ = [
    "CME_EU_TICK",
    "CME_US_TICK",
    "Region",
    "TemperatureModel",
    "WeatherFuture",
    "WeatherIndex",
    "WeatherOption",
    "burn",
    "burn_price",
    "daily_degree_days",
    "ensemble_summary",
    "monthly",
    "normals",
    "revisions",
    "strip",
    "vs_normal",
]
