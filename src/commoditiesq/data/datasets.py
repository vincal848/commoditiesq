"""Query types: what a caller can ask each dataset for.

Output shapes live in core/schemas.py; these define the inputs. String dates
and lists are accepted and normalized, so `cq.get(..., start="2025-01-01",
stations=["USW00094728"])` works.
"""

from dataclasses import dataclass, fields
from datetime import date


@dataclass(frozen=True)
class Query:
    start: date
    end: date  # inclusive

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in ("start", "end") and isinstance(v, str):
                object.__setattr__(self, f.name, date.fromisoformat(v))
            elif isinstance(v, list):
                object.__setattr__(self, f.name, tuple(v))
        if self.start > self.end:
            raise ValueError(f"start {self.start} is after end {self.end}")


@dataclass(frozen=True)
class Location:
    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class SpotQuery(Query):
    locations: tuple[str, ...]


@dataclass(frozen=True)
class FxQuery(Query):
    currencies: tuple[str, ...] = ("EUR", "GBP")


@dataclass(frozen=True)
class RateQuery(Query):
    series: tuple[str, ...] = ("tbill_3m",)


@dataclass(frozen=True)
class WeatherObsQuery(Query):
    stations: tuple[str, ...]  # GHCNh station ids, e.g. USW00094728 (Central Park)


@dataclass(frozen=True)
class WeatherForecastQuery(Query):
    locations: tuple[Location, ...]
    model: str = "gfs_seamless"
    max_lead_days: int = 7


@dataclass(frozen=True)
class CotQuery(Query):
    markets: tuple[str, ...]  # CFTC contract market codes


@dataclass(frozen=True)
class InventoryQuery(Query):
    series: tuple[str, ...]  # e.g. working_gas_lower48, crude_commercial


@dataclass(frozen=True)
class PetroleumSupplyQuery(Query):
    series: tuple[str, ...] = ()  # e.g. crude_imports, products_supplied; empty: every balance line


@dataclass(frozen=True)
class FuelReceiptsQuery(Query):
    balancing_authorities: tuple[str, ...] = ()  # EIA codes, e.g. NYIS, PJM, ERCO; empty: all
    fuel_groups: tuple[str, ...] = ()  # Coal, Natural Gas, Petroleum, Petroleum Coke, Other Gas


@dataclass(frozen=True)
class GenerationQuery(Query):
    balancing_authorities: tuple[str, ...] = ()  # EIA codes; empty: all


@dataclass(frozen=True)
class GeneratorQuery(Query):
    """EIA-860 data years start.year through end.year."""

    balancing_authorities: tuple[str, ...] = ()


@dataclass(frozen=True)
class FuturesQuery(Query):
    roots: tuple[str, ...]  # e.g. CL, NG
    contracts: int = 4  # nearest N contracts per trade date


@dataclass(frozen=True)
class AuctionQuery(Query):
    pass


@dataclass(frozen=True)
class DegreeDayQuery(Query):
    weighting: str = "Population"  # Population, UtilityGas (gas-weighted HDD), Electricity, ...
    variables: tuple[str, ...] = ("hdd", "cdd")
    regions: tuple[str, ...] = ()  # census division names or CONUS; empty: all


@dataclass(frozen=True)
class LoadQuery(Query):
    iso: str  # NYISO, ISONE, CAISO, MISO, ERCOT
    zones: tuple[str, ...] = ()  # empty: every zone the ISO reports, plus TOTAL


@dataclass(frozen=True)
class PowerLmpQuery(Query):
    iso: str  # NYISO, ISONE, CAISO, MISO, ERCOT
    market: str = "DA"  # DA, RT (hourly), RT15, RT5
    locations: tuple[str, ...] = ()  # empty: whatever the ISO returns by default
