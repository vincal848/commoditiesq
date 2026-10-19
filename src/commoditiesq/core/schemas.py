"""Canonical schemas for every dataset the data layer returns.

Fetchers map vendor responses onto these, so everything above the data layer
sees one shape per dataset whatever the vendor. Polars dtypes are Arrow types,
so frames convert to pyarrow and PyKX without copying.

Every schema ends with the provenance columns:
    source         vendor that supplied the row
    unit           e.g. "USD/bbl", "USD/MMBtu", "USD/MWh", "degF", "bbl"
    currency       ISO 4217, null where it does not apply (weather, volumes)
    available_utc  when the value became known; filter on it to keep
                   backtests point-in-time
"""

import polars as pl

from .errors import SchemaError

UTC = pl.Datetime("us", "UTC")

PROVENANCE: dict[str, pl.DataType] = {
    "source": pl.String(),
    "unit": pl.String(),
    "currency": pl.String(),
    "available_utc": UTC,
}


def _schema(**columns: pl.DataType) -> pl.Schema:
    return pl.Schema({**columns, **PROVENANCE})


FUTURES_SETTLEMENTS = _schema(
    trade_date=pl.Date(),
    root=pl.String(),  # CL, BZ, NG, HO, RB, ...
    contract=pl.String(),  # exchange code, e.g. CLZ26
    delivery_start=pl.Date(),
    delivery_end=pl.Date(),
    settle=pl.Float64(),
    volume=pl.Int64(),
    open_interest=pl.Int64(),
)

INTEREST_RATES = _schema(
    ts_utc=UTC,  # observation date
    series=pl.String(),  # e.g. tbill_3m, sofr
    rate=pl.Float64(),  # annual, as a decimal (0.05 is 5%), on the series' own quoting basis
)

FX_RATES = _schema(
    ts_utc=UTC,  # observation date (FRED: noon buying rates in New York)
    base=pl.String(),  # the currency priced, ISO 4217, e.g. EUR
    usd_per_unit=pl.Float64(),  # US dollars for one unit of it
)

SPOT_PRICES = _schema(
    ts_utc=UTC,
    location=pl.String(),  # hub or pricing point, e.g. Henry Hub, Cushing
    price=pl.Float64(),
)

POWER_LMP = _schema(
    ts_utc=UTC,  # interval start
    iso=pl.String(),
    node=pl.String(),  # zone, hub or bus
    market=pl.String(),  # DA or RT
    interval_minutes=pl.Int32(),
    lmp=pl.Float64(),
    energy=pl.Float64(),
    congestion=pl.Float64(),
    loss=pl.Float64(),
)

INVENTORIES = _schema(
    period_end=pl.Date(),
    series=pl.String(),  # e.g. crude_commercial, working_gas
    region=pl.String(),
    value=pl.Float64(),
)

# Weekly flows in the EIA balance sheet (WPSR Table 1): kb/d, same shape as inventories.
PETROLEUM_SUPPLY = _schema(
    period_end=pl.Date(),
    series=pl.String(),  # e.g. crude_imports, refinery_crude_input, crude_adjustment
    region=pl.String(),
    value=pl.Float64(),
)

# EIA-923 fuel deliveries to power plants: one row per plant, month, fuel and contract.
FUEL_RECEIPTS = _schema(
    month=pl.Date(),  # first day of the delivery month
    plant_id=pl.Int64(),
    plant_name=pl.String(),
    state=pl.String(),
    balancing_authority=pl.String(),
    energy_source=pl.String(),  # BIT, SUB, LIG, NG, DFO, RFO, ...
    fuel_group=pl.String(),  # Coal, Natural Gas, Petroleum, ...
    quantity=pl.Float64(),  # short tons, Mcf or barrels
    heat_content=pl.Float64(),  # MMBtu per unit of quantity
    price=pl.Float64(),  # delivered cost, USD/MMBtu; null where EIA withholds it
)

# EIA-923 page 1: monthly fuel burned for electricity and net generation, per plant, prime mover, fuel.
PLANT_GENERATION = _schema(
    month=pl.Date(),
    plant_id=pl.Int64(),
    plant_name=pl.String(),
    balancing_authority=pl.String(),
    prime_mover=pl.String(),  # CT, CA, GT, ST, IC, HY, WT, PV, NB, ...
    energy_source=pl.String(),
    fuel_mmbtu=pl.Float64(),  # fuel consumed for electricity
    net_generation_mwh=pl.Float64(),
)

# EIA-860 operable generators at the end of each data year.
GENERATORS = _schema(
    year=pl.Int32(),
    plant_id=pl.Int64(),
    generator_id=pl.String(),
    plant_name=pl.String(),
    state=pl.String(),
    balancing_authority=pl.String(),
    technology=pl.String(),
    prime_mover=pl.String(),
    energy_source=pl.String(),  # primary fuel (Energy Source 1)
    nameplate_mw=pl.Float64(),
    summer_mw=pl.Float64(),
    winter_mw=pl.Float64(),
    operating_year=pl.Int32(),
    retirement_year=pl.Int32(),  # planned; null if none
)

WEATHER_OBS = _schema(
    ts_utc=UTC,
    station=pl.String(),
    variable=pl.String(),  # temperature, dewpoint, wind_speed, ...
    value=pl.Float64(),
)

WEATHER_FORECAST = _schema(
    issued_utc=UTC,
    valid_utc=UTC,
    location=pl.String(),
    model=pl.String(),  # GFS, HRRR, ECMWF-IFS, ...
    member=pl.Int32(),  # 0 for deterministic runs
    variable=pl.String(),
    value=pl.Float64(),
)

LOAD = _schema(
    ts_utc=UTC,  # interval start
    iso=pl.String(),
    zone=pl.String(),  # load zone, or TOTAL for the ISO-wide figure
    load_mw=pl.Float64(),
)

DEGREE_DAYS = _schema(
    date=pl.Date(),
    region=pl.String(),  # census division or CONUS
    weighting=pl.String(),  # Population, UtilityGas, ...
    variable=pl.String(),  # hdd or cdd
    value=pl.Float64(),
)

ALLOWANCE_AUCTIONS = _schema(
    auction=pl.Int32(),
    date=pl.Date(),
    program=pl.String(),  # RGGI, ...
    offering=pl.String(),  # current, or future_vintage (allowances for a later compliance period)
    quantity_offered=pl.Int64(),
    ccr_sold=pl.Int64(),  # cost containment reserve; null when none
    quantity_sold=pl.Int64(),
    clearing_price=pl.Float64(),
    total_proceeds=pl.Float64(),
)

COT_POSITIONS = _schema(
    report_date=pl.Date(),  # the Tuesday positions are as of
    market_code=pl.String(),  # CFTC contract market code, e.g. 067651 for WTI
    market=pl.String(),
    category=pl.String(),  # producer, swap, managed_money, other, nonreportable
    long=pl.Int64(),
    short=pl.Int64(),
    spread=pl.Int64(),  # null for categories that report no spreading
    open_interest=pl.Int64(),
)

# Daily settlements of options on futures (exchange files, DataMine, vendor exports).
OPTION_SETTLEMENTS = _schema(
    trade_date=pl.Date(),
    root=pl.String(),  # the underlying futures root, e.g. CL
    underlying=pl.String(),  # the futures contract the option exercises into, e.g. CLM24
    expiry=pl.Date(),  # the option's last trading day
    strike=pl.Float64(),
    kind=pl.String(),  # "call" or "put"
    settle=pl.Float64(),  # premium, in the futures' price unit
    volume=pl.Int64(),
    open_interest=pl.Int64(),
)

# Exchange performance bond (margin) requirements per contract, by delivery-month range.
EXCHANGE_MARGINS = _schema(
    effective_date=pl.Date(),
    root=pl.String(),
    start_month=pl.Date(),  # first delivery month the rate covers (first of month)
    end_month=pl.Date(),  # last delivery month it covers, inclusive
    maintenance=pl.Float64(),  # per contract, in `currency`
    initial=pl.Float64(),  # per contract; equal to maintenance where the exchange sets one rate
)

SCHEMAS: dict[str, pl.Schema] = {
    "futures_settlements": FUTURES_SETTLEMENTS,
    "spot_prices": SPOT_PRICES,
    "interest_rates": INTEREST_RATES,
    "fx_rates": FX_RATES,
    "power_lmp": POWER_LMP,
    "inventories": INVENTORIES,
    "petroleum_supply": PETROLEUM_SUPPLY,
    "fuel_receipts": FUEL_RECEIPTS,
    "plant_generation": PLANT_GENERATION,
    "generators": GENERATORS,
    "weather_obs": WEATHER_OBS,
    "weather_forecast": WEATHER_FORECAST,
    "cot_positions": COT_POSITIONS,
    "load": LOAD,
    "degree_days": DEGREE_DAYS,
    "allowance_auctions": ALLOWANCE_AUCTIONS,
    "option_settlements": OPTION_SETTLEMENTS,
    "exchange_margins": EXCHANGE_MARGINS,
}


def validate(frame: pl.DataFrame, dataset: str) -> pl.DataFrame:
    """Check `frame` against the canonical schema for `dataset`.

    Returns the frame with columns in canonical order, so frames from
    different vendors concatenate directly. Raises SchemaError on missing,
    extra or mistyped columns, or on rows without `available_utc`.
    """
    try:
        schema = SCHEMAS[dataset]
    except KeyError:
        raise SchemaError(f"unknown dataset {dataset!r}; known: {sorted(SCHEMAS)}") from None

    missing = [c for c in schema if c not in frame.schema]
    extra = [c for c in frame.schema if c not in schema]
    if missing or extra:
        raise SchemaError(f"{dataset}: missing columns {missing}, unexpected columns {extra}")

    wrong = {c: (str(frame.schema[c]), str(t)) for c, t in schema.items() if frame.schema[c] != t}
    if wrong:
        detail = ", ".join(f"{c} is {got}, expected {want}" for c, (got, want) in wrong.items())
        raise SchemaError(f"{dataset}: {detail}")

    nulls = frame["available_utc"].null_count()
    if nulls:
        raise SchemaError(f"{dataset}: {nulls} rows have no available_utc")

    return frame.select(schema.names())
