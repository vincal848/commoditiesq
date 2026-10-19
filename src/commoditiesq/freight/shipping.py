"""Freight: FFAs on Baltic indices, Worldscale, voyage economics and freight-adjusted arbitrage.

FFAs and freight futures (ICE, CME, EEX, SGX) are cash-settled on the average of the Baltic
Exchange's assessments of a route or basket over the month's publication days: the Capesize
timecharter future pays the average of the Capesize 5TC index ($/day) on each publication day,
one lot being one day of time charter (ICE product spec 6729754). An FFA is therefore a
fixed-for-floating swap on the index, and ffa() builds it as a CommoditySwap fixing on UK
business days, so pricing, risk, hedging and counterparty exposure all apply to it. Tanker
routes quoted in Worldscale points convert to $/t with the route's flat rate (WS100).

Voyage economics follow the usual chartering arithmetic: a voyage's cost is hire (or the
vessel's daily cost) times days, plus bunkers, port and canal costs; the time-charter
equivalent (TCE) of a voyage freight is (freight revenue - voyage costs) / days, the number
owners compare across routes. A cargo moves when the destination price exceeds the origin
price plus freight and losses: the freight-adjusted arbitrage.
"""

from collections.abc import Sequence
from datetime import date

from ..instruments.calendars import UK
from ..pricing.products import CommoditySwap


def ffa(index: str, year: int, month: int, fixed: float) -> CommoditySwap:
    """A monthly FFA on `index` (an underlying name in the Market, e.g. "BCI5TC"): receives the
    month's average assessment and pays `fixed`, per lot, at the month's last publication day.
    Publication days are UK business days (the Baltic Exchange publishes from London)."""
    first = date(year, month, 1)
    nxt = date(year + month // 12, month % 12 + 1, 1)
    days = tuple(
        d
        for d in (date.fromordinal(k) for k in range(first.toordinal(), nxt.toordinal()))
        if UK.is_business_day(d)
    )
    return CommoditySwap(index, fixed, days)


def ffa_strip(index: str, months: Sequence[tuple[int, int]], fixed: float) -> list[CommoditySwap]:
    """A quarter or calendar strip: one monthly FFA per (year, month), all at `fixed` (strips
    trade as the average of their months, so equal lots per month)."""
    return [ffa(index, y, m, fixed) for y, m in months]


def worldscale_to_usd_per_tonne(ws: float, flat_rate: float) -> float:
    """$/t freight for a Worldscale rate: WS points / 100 x the route's flat rate (WS100, $/t)."""
    return ws / 100.0 * flat_rate


def voyage_cost(
    daily_hire: float,
    days: float,
    bunker_tonnes: float = 0.0,
    bunker_price: float = 0.0,
    port_costs: float = 0.0,
    canal_costs: float = 0.0,
) -> float:
    """Total cost of a voyage in dollars: hire x days + bunkers + port and canal costs."""
    if days < 0:
        raise ValueError("days must be non-negative")
    return daily_hire * days + bunker_tonnes * bunker_price + port_costs + canal_costs


def time_charter_equivalent(
    freight_per_tonne: float, cargo_tonnes: float, days: float, voyage_costs: float = 0.0
) -> float:
    """$/day a voyage earns the owner: (freight x cargo - bunkers, port and canal costs) / days."""
    if days <= 0:
        raise ValueError("days must be positive")
    return (freight_per_tonne * cargo_tonnes - voyage_costs) / days


def voyage_days(distance_nm: float, speed_knots: float, port_days: float = 0.0) -> float:
    """Days at sea for a distance in nautical miles at a speed in knots, plus port time."""
    if speed_knots <= 0:
        raise ValueError("speed must be positive")
    return distance_nm / (speed_knots * 24.0) + port_days


def arbitrage(
    origin: float, destination: float, freight: float, loss: float = 0.0, other: float = 0.0
) -> float:
    """Freight-adjusted margin of moving one unit: destination - origin - freight - other
    costs, with `loss` the fraction of the cargo lost in transit (evaporation, boil-off,
    shrinkage), valued at the destination. Positive: the arbitrage is open."""
    if not 0 <= loss < 1:
        raise ValueError("loss is a fraction in [0, 1)")
    return destination * (1 - loss) - origin - freight - other
