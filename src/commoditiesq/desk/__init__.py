"""Desk operations: a trade blotter with daily mark-to-market, risk limits, a library of
historical stress windows and an initial-margin estimate on the SPAN scenario grid."""

from ..risk.var import root_of
from .blotter import Blotter, Trade, book_summary, contracts, mtm_report
from .exchange_margins import implied_scan_ranges, outright_margins
from .limits import Limit, limit_report, measure
from .margin import MarginEstimate, scan_range_from_history, span_margin, span_scenarios
from .scenarios import HISTORICAL, Window, historical_scenarios

__all__ = [
    "HISTORICAL",
    "Blotter",
    "Limit",
    "MarginEstimate",
    "Trade",
    "Window",
    "book_summary",
    "contracts",
    "historical_scenarios",
    "implied_scan_ranges",
    "limit_report",
    "measure",
    "mtm_report",
    "outright_margins",
    "root_of",
    "scan_range_from_history",
    "span_margin",
    "span_scenarios",
]
