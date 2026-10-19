"""CommoditiesQ: quantitative energy-commodity modeling over a C++ core.

Design: docs/ARCHITECTURE.md. Milestones: docs/ROADMAP.md.
"""

from importlib.metadata import version

from . import curves, instruments, models, pricing, weather
from .data import Location, clear_data_home, get, get_data_home, vendors
from .quick import curve, discount_curve, fx_rates, greeks, market, price, risk_free_rate

__version__ = version("commoditiesq")
__all__ = [
    "Location",
    "clear_data_home",
    "curve",
    "curves",
    "discount_curve",
    "fx_rates",
    "get",
    "get_data_home",
    "greeks",
    "instruments",
    "market",
    "models",
    "price",
    "pricing",
    "risk_free_rate",
    "vendors",
    "weather",
]
