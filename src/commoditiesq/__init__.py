"""CommoditiesQ: quantitative energy-commodity modeling over a C++ core.

Design: docs/ARCHITECTURE.md. Milestones: docs/ROADMAP.md.
"""

from importlib.metadata import version

from . import curves, instruments, models, pricing, weather
from .data import Location, clear_data_home, get, get_data_home, vendors

__version__ = version("commoditiesq")
__all__ = [
    "Location",
    "clear_data_home",
    "curves",
    "get",
    "get_data_home",
    "instruments",
    "models",
    "pricing",
    "vendors",
    "weather",
]
