"""Commodity units: exact conversions within a dimension, heat content across them.

Energy, volume and mass convert exactly within their own dimension. Crossing
from volume or mass to energy needs a commodity's heat content, which is an
approximation (EIA averages), so it is never done implicitly.
"""

import numpy as np
import numpy.typing as npt

# Spread functions take scalars or arrays (e.g. simulated price paths) and broadcast.
Price = float | npt.NDArray[np.float64]

# unit -> (dimension, size in the dimension's base unit). Bases: MMBtu, bbl, tonne.
_BTU_PER_KWH = 3412.141633
_UNITS: dict[str, tuple[str, float]] = {
    "MMBtu": ("energy", 1.0),
    "therm": ("energy", 0.1),
    "Dth": ("energy", 1.0),  # dekatherm
    "MWh": ("energy", _BTU_PER_KWH / 1000.0),
    "kWh": ("energy", _BTU_PER_KWH / 1e6),
    "GJ": ("energy", 1e9 / 1055.05585262 / 1e6),
    "bbl": ("volume", 1.0),
    "kbbl": ("volume", 1000.0),
    "gal": ("volume", 1 / 42.0),
    "m3": ("volume", 1 / 0.158987294928),
    "Mcf": ("gas_volume", 1.0),
    "Bcf": ("gas_volume", 1e6),
    "tonne": ("mass", 1.0),
    "short_ton": ("mass", 0.90718474),
}

# commodity -> (MMBtu per base unit, dimension). EIA approximate heat content
# (Monthly Energy Review, appendix A); override with your own if you need precision.
HEAT_CONTENT: dict[str, tuple[float, str]] = {
    "crude": (5.800, "volume"),  # per bbl
    "distillate": (5.774, "volume"),
    "gasoline": (5.053, "volume"),  # finished motor gasoline, with ethanol
    "propane": (3.841, "volume"),
    "natgas": (1.037, "gas_volume"),  # per Mcf
    "coal": (18.9 / 0.90718474, "mass"),  # ~18.9 MMBtu per short ton (US average)
    # API2 and Newcastle basis: 6,000 kcal/kg NAR = 25.1208 GJ/t, at 1.055056 GJ/MMBtu.
    "coal_6000nar": (6_000 * 4.1868e-3 / 1.055056, "mass"),
}


def _unit(name: str) -> tuple[str, float]:
    try:
        return _UNITS[name]
    except KeyError:
        raise ValueError(f"unknown unit {name!r}; known: {sorted(_UNITS)}") from None


def convert(value: float, src: str, dst: str, commodity: str | None = None) -> float:
    """Convert a quantity. Across energy and volume/mass, pass the commodity for its heat content."""
    src_dim, src_size = _unit(src)
    dst_dim, dst_size = _unit(dst)
    base = value * src_size
    if src_dim != dst_dim:
        if commodity is None:
            raise ValueError(f"converting {src} to {dst} needs a commodity (heat content)")
        if commodity not in HEAT_CONTENT:
            raise ValueError(f"no heat content for {commodity!r}; known: {sorted(HEAT_CONTENT)}")
        mmbtu_per, dim = HEAT_CONTENT[commodity]
        if src_dim == "energy" and dst_dim == dim:
            base /= mmbtu_per
        elif dst_dim == "energy" and src_dim == dim:
            base *= mmbtu_per
        else:
            raise ValueError(f"cannot convert {src} to {dst} for {commodity}")
    return base / dst_size


def convert_price(price: float, src: str, dst: str, commodity: str | None = None) -> float:
    """Convert a price per `src` unit to a price per `dst` unit (the inverse of a quantity conversion)."""
    return price / convert(1.0, src, dst, commodity)


def heat_rate(value: float, src: str, dst: str) -> float:
    """Convert between MMBtu/MWh, Btu/kWh and thermal efficiency (fraction)."""
    to_mmbtu_per_mwh = {
        "MMBtu/MWh": lambda v: v,
        "Btu/kWh": lambda v: v / 1000.0,
        "efficiency": lambda v: _BTU_PER_KWH / 1000.0 / v,
    }
    from_mmbtu_per_mwh = {
        "MMBtu/MWh": lambda v: v,
        "Btu/kWh": lambda v: v * 1000.0,
        "efficiency": lambda v: _BTU_PER_KWH / 1000.0 / v,
    }
    if src not in to_mmbtu_per_mwh or dst not in from_mmbtu_per_mwh:
        raise ValueError(f"heat rate units are {sorted(to_mmbtu_per_mwh)}")
    return float(from_mmbtu_per_mwh[dst](to_mmbtu_per_mwh[src](value)))


def crack_spread(
    crude: float,
    gasoline: float = 0.0,
    distillate: float = 0.0,
    ratio: tuple[int, int, int] = (3, 2, 1),
) -> float:
    """Refining margin in $/bbl per barrel of crude.

    crude in $/bbl; gasoline (RBOB) and distillate (ULSD) in $/gal, as NYMEX quotes them.
    ratio = (crude, gasoline, distillate) barrels, e.g. 3-2-1 or 1-1-0.
    """
    n_crude, n_gas, n_dist = ratio
    if n_crude <= 0 or n_gas + n_dist != n_crude:
        raise ValueError("ratio must be (crude, gasoline, distillate) with gasoline + distillate == crude")
    products = n_gas * convert_price(gasoline, "gal", "bbl") + n_dist * convert_price(
        distillate, "gal", "bbl"
    )
    return (products - n_crude * crude) / n_crude


def spark_spread(
    power: Price,
    gas: Price,
    heat_rate: Price,
    vom: Price = 0.0,
    carbon: Price = 0.0,
    emission_rate: Price = 0.0,
) -> Price:
    """Generation margin in $/MWh: power ($/MWh) - heat_rate (MMBtu/MWh) x gas ($/MMBtu) - VOM - carbon cost.

    With carbon ($/t) and emission_rate (t/MWh) this is the clean spark spread.
    """
    return power - heat_rate * gas - vom - carbon * emission_rate


def dark_spread(
    power: Price,
    coal: Price,
    heat_rate: Price,
    vom: Price = 0.0,
    carbon: Price = 0.0,
    emission_rate: Price = 0.0,
) -> Price:
    """Coal generation margin in $/MWh; coal in $/MMBtu (convert $/t with convert_price and coal_6000nar).

    With carbon ($/t) and emission_rate (t/MWh, about 0.9-1.0 for coal) this is the clean dark spread.
    """
    return spark_spread(power, coal, heat_rate, vom, carbon, emission_rate)
