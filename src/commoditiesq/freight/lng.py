"""LNG: shipping cost per MMBtu, netbacks, and the US cargo's cancellation option.

US LNG is sold free on board at a Henry Hub-linked price: Cheniere's term offtakers typically
pay about 115% of the Henry Hub settlement for the loading month for feedgas, plus a
liquefaction fee of $2.25-3.50/MMBtu owed whether or not the cargo is lifted (take-or-pay), and
may cancel a cargo with 45-60 days' notice (Argus, 2020, "Up to 25 US LNG cargoes may be
cancelled"; Cheniere SPAs filed with the SEC). The fee is sunk, so the offtaker lifts when the
cargo's netback beats the feedgas cost: the cargo is an option on the spread between the
delivered price (TTF, NBP, JKM) and 1.15 x Henry Hub, struck at shipping and regas costs,
expiring at the notice date.

Per loaded MMBtu, with `loss` the boil-off share lost on the voyage:

    netback = (1 - loss) x delivered price - shipping - regas
    lift if netback > slope x Henry Hub

cargo_option prices it as (1 - loss) x a spread option on (delivered - slope / (1 - loss) x
HH - costs / (1 - loss)), which Kirk or Monte Carlo spread engines value with the market's vols
and correlation.
"""

from dataclasses import dataclass
from datetime import date

from ..pricing.market import Market
from ..pricing.products import SpreadOption
from ..quick import price as _price

HH_SLOPE = 1.15  # feedgas: 115% of Henry Hub in Cheniere-style SPAs


def shipping_cost_per_mmbtu(
    daily_charter: float,
    round_trip_days: float,
    cargo_mmbtu: float,
    boil_off_per_day: float = 0.0,
    fuel_cost: float = 0.0,
    canal_cost: float = 0.0,
    port_cost: float = 0.0,
) -> float:
    """Cost per MMBtu delivered: (charter x round-trip days + fuel + canal + port costs) /
    MMBtu delivered (the cargo less boil-off on the laden leg, half the round trip)."""
    if cargo_mmbtu <= 0 or round_trip_days <= 0:
        raise ValueError("cargo and round trip must be positive")
    delivered = cargo_mmbtu * (1 - boil_off_per_day * round_trip_days / 2)
    return (daily_charter * round_trip_days + fuel_cost + canal_cost + port_cost) / delivered


def netback(delivered_price: float, shipping: float, regas: float = 0.0, loss: float = 0.0) -> float:
    """Value of a loaded MMBtu at the loading port: (1 - loss) x delivered - shipping - regas."""
    if not 0 <= loss < 1:
        raise ValueError("loss is a fraction in [0, 1)")
    return (1 - loss) * delivered_price - shipping - regas


def us_fob_cost(henry_hub: float, fee: float = 0.0, slope: float = HH_SLOPE) -> float:
    """FOB cost of a US cargo per MMBtu: slope x Henry Hub + the liquefaction fee."""
    return slope * henry_hub + fee


@dataclass(frozen=True)
class CargoOption:
    option: SpreadOption  # on delivered - slope/(1 - loss) x HH - costs/(1 - loss)
    scale: float  # 1 - loss: multiply the option's price by it (per loaded MMBtu)

    def price(self, market: Market) -> float:
        """Value per loaded MMBtu with cq.price's default spread engine (Kirk)."""
        return self.scale * _price(self.option, market)


def cargo_option(
    delivered: str,
    henry_hub: str,
    notice_date: date,
    shipping: float,
    regas: float = 0.0,
    loss: float = 0.0,
    slope: float = HH_SLOPE,
) -> CargoOption:
    """The right to lift a US cargo (fee sunk): pays max(netback - slope x HH, 0) per loaded
    MMBtu, decided at `notice_date`. `delivered` and `henry_hub` are underlying names in the
    Market (the contracts for the delivery and loading months)."""
    if not 0 <= loss < 1:
        raise ValueError("loss is a fraction in [0, 1)")
    keep = 1 - loss
    option = SpreadOption(delivered, henry_hub, slope / keep, (shipping + regas) / keep, notice_date, "call")
    return CargoOption(option, keep)
