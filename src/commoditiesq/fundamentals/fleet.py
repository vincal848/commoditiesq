"""A supply-stack fleet from EIA data: capacity from EIA-860, heat rates from EIA-923.

Fossil units (gas, oil, coal) are dispatchable: one unit per plant, technology
and fuel, at summer capacity, with the plant's own heat rate (fuel burned for
electricity over net generation). Combined-cycle parts (CT, CA, CS) form one
unit because EIA-923 reports the pair's fuel and output together. Nuclear,
hydro, wind, solar and the rest enter at their average output over the
generation data. Storage is left out: it shifts energy but adds none.
"""

import calendar
from collections.abc import Mapping

import polars as pl

from .supply_stack import DISPATCHABLE, Unit

FUEL_CLASS: Mapping[str, str] = {
    "NG": "gas",
    "DFO": "oil",
    "RFO": "oil",
    "KER": "oil",
    "JF": "oil",
    "BIT": "coal",
    "SUB": "coal",
    "LIG": "coal",
    "RC": "coal",
    "WC": "coal",
    "NUC": "uranium",
}  # everything else (hydro, wind, solar, biomass, waste) is "free"
COMBINED_CYCLE = {"CT": "CC", "CA": "CC", "CS": "CC"}
STORAGE = ("BA", "PS", "FW", "CE")  # batteries, pumped storage, flywheels, compressed air
DEFAULT_HEAT_RATE = {"CC": 7.6, "GT": 11.0, "ST": 10.5, "IC": 9.5}  # MMBtu/MWh, typical by technology
VOM = {"CC": 3.0, "GT": 5.0, "ST": 4.5, "IC": 6.0}  # USD/MWh
CO2_PER_MMBTU = {"gas": 0.05306, "oil": 0.07396, "coal": 0.0953}  # t/MMBtu (EPA emission factors)
NUCLEAR = (10.4, 2.0)  # heat rate, VOM


def _classified(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(~pl.col("prime_mover").is_in(STORAGE)).with_columns(
        pl.col("energy_source").replace_strict(FUEL_CLASS, default="free").alias("fuel"),
        pl.col("prime_mover").replace(COMBINED_CYCLE).alias("tech"),
    )


def build_fleet(
    generators: pl.DataFrame, generation: pl.DataFrame, heat_rate_bounds: tuple[float, float] = (6.0, 20.0)
) -> list[Unit]:
    """Units for SupplyStack from EIA-860 generators and EIA-923 plant_generation of one region.

    A heat rate outside heat_rate_bounds (start-up fuel with little output, CHP accounting) or with no
    generation falls back to the technology default.
    """
    gen = _classified(generation)
    months = gen["month"].unique().to_list()
    hours = sum(calendar.monthrange(m.year, m.month)[1] for m in months) * 24 or 8760

    plant_rates = (
        gen.filter(pl.col("fuel").is_in(DISPATCHABLE))
        .group_by("plant_id", "tech", "fuel")
        .agg(pl.col("fuel_mmbtu").sum(), pl.col("net_generation_mwh").sum())
        .filter(pl.col("net_generation_mwh") > 0)
        .with_columns((pl.col("fuel_mmbtu") / pl.col("net_generation_mwh")).alias("heat_rate"))
        .filter(pl.col("heat_rate").is_between(*heat_rate_bounds))
        .select("plant_id", "tech", "fuel", "heat_rate")
    )
    dispatchable = (
        _classified(generators)
        .filter(pl.col("fuel").is_in(DISPATCHABLE))
        .group_by("plant_id", "tech", "fuel")
        .agg(pl.col("summer_mw").fill_null(0.0).sum())
        .join(plant_rates, on=["plant_id", "tech", "fuel"], how="left")
        .sort("plant_id", "tech", "fuel")
    )
    units = []
    for plant, tech, fuel, mw, rate in dispatchable.iter_rows():
        heat_rate = rate if rate is not None else DEFAULT_HEAT_RATE.get(tech, 10.5)
        co2 = heat_rate * CO2_PER_MMBTU[fuel]
        units.append(Unit(f"{plant}_{tech}_{fuel}", mw, heat_rate, fuel, VOM.get(tech, 4.5), co2))

    must_run = (
        gen.filter(~pl.col("fuel").is_in(DISPATCHABLE))
        .group_by("plant_id", "energy_source", "fuel")
        .agg(pl.col("net_generation_mwh").sum())
        .sort("plant_id", "energy_source")
    )
    for plant, source, fuel, mwh in must_run.iter_rows():
        mw = max(mwh, 0.0) / hours
        if fuel == "uranium":
            units.append(Unit(f"{plant}_{source}", mw, NUCLEAR[0], "uranium", NUCLEAR[1]))
        else:
            units.append(Unit(f"{plant}_{source}", mw, 0.0, "free", 0.0))
    return units
