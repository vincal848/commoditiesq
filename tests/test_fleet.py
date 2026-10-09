"""A NYISO supply stack built from EIA data and calibrated to day-ahead prices.

Goals:
- EIA-860 generators and EIA-923 plant generation parse to canonical frames (checked against values
  read straight from EIA's sheets), stamped when EIA publishes them;
- the fleet takes capacity from EIA-860 and each plant's actual heat rate from EIA-923; combined-cycle
  parts form one unit; nuclear, hydro, wind and solar enter at their average output; storage is left out;
- calibration recovers known parameters exactly from prices the stack itself generated;
- out of sample (fit June, test July; fit June-July, test August 2024) against the hand-set M5 fleet
  calibrated the same way. Result: the EIA fleet tracks the shape of NYISO day-ahead energy prices
  better (correlation 0.66 vs 0.47) but its error is no smaller; letting the price cap act as a
  scarcity indicator gives the EIA fleet a clear win (MAE 7.1 vs 7.9 $/MWh) at the cost of
  parameters that no longer mean availability and markup.
"""

from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from commoditiesq.core.schemas import validate
from commoditiesq.data.datasets import GenerationQuery, GeneratorQuery
from commoditiesq.data.fetcher import fetcher
from commoditiesq.evaluation import diebold_mariano, mae
from commoditiesq.fundamentals import StackFit, Unit, build_fleet, calibrate_stack

FIXTURES = Path(__file__).parent / "fixtures"


@cache
def _generators() -> pl.DataFrame:
    raw = {
        "2022/plant": (FIXTURES / "eia860_2022_plant.xlsx").read_bytes(),
        "2022/generator": (FIXTURES / "eia860_2022_generator.xlsx").read_bytes(),
    }
    q = GeneratorQuery(date(2022, 1, 1), date(2022, 12, 31))
    return validate(fetcher("generators", "eia").transform(raw, q), "generators")


@cache
def _generation() -> pl.DataFrame:
    raw = {"2023": (FIXTURES / "eia923_2023_subset.xlsx").read_bytes()}
    q = GenerationQuery(date(2023, 1, 1), date(2023, 12, 31))
    return validate(fetcher("plant_generation", "eia").transform(raw, q), "plant_generation")


@cache
def _fleet() -> tuple[Unit, ...]:
    return tuple(build_fleet(_generators(), _generation()))


def test_generators_parse() -> None:
    g = _generators()
    rav = g.filter(pl.col("plant_id") == 2500).sort("generator_id")
    assert rav.height == 8
    assert rav["summer_mw"].sum() == pytest.approx(2010.8)
    unit3 = rav.filter(pl.col("generator_id") == "3").row(0, named=True)
    assert unit3["plant_name"] == "Ravenswood"
    assert unit3["prime_mover"] == "ST"
    assert unit3["energy_source"] == "NG"
    assert unit3["nameplate_mw"] == 1027
    assert unit3["summer_mw"] == pytest.approx(988.7)
    assert unit3["operating_year"] == 1965
    assert unit3["balancing_authority"] == "NYIS"
    assert unit3["year"] == 2022
    # The year's final EIA-860 release is out by October of the next year.
    assert unit3["available_utc"] == datetime(2023, 10, 1, 4, tzinfo=UTC)
    gas = g.filter(pl.col("energy_source") == "NG")["summer_mw"].sum()
    assert gas == pytest.approx(23_715.9)


def test_generators_filter_by_balancing_authority() -> None:
    raw = {
        "2022/plant": (FIXTURES / "eia860_2022_plant.xlsx").read_bytes(),
        "2022/generator": (FIXTURES / "eia860_2022_generator.xlsx").read_bytes(),
    }
    q = GeneratorQuery(date(2022, 1, 1), date(2022, 12, 31), balancing_authorities=("PJM",))
    assert fetcher("generators", "eia").transform(raw, q).height == 0


def test_plant_generation_parse() -> None:
    gen = _generation().filter((pl.col("plant_id") == 2500) & (pl.col("prime_mover") == "CT"))
    ng = gen.filter(pl.col("energy_source") == "NG").sort("month")
    assert ng.height == 12
    jan = ng.row(0, named=True)
    assert jan["month"] == date(2023, 1, 1)
    assert jan["fuel_mmbtu"] == 1_309_203
    assert jan["net_generation_mwh"] == pytest.approx(182_365.13)
    assert jan["balancing_authority"] == "NYIS"
    assert jan["available_utc"] == datetime(2023, 4, 1, 4, tzinfo=UTC)
    # The twelve months add up to EIA's own annual columns.
    assert ng["fuel_mmbtu"].sum() == pytest.approx(13_997_643)
    assert ng["net_generation_mwh"].sum() == pytest.approx(1_902_488.6)


def _unit(name: str) -> Unit:
    return next(u for u in _fleet() if u.name == name)


def test_fleet_heat_rates_come_from_each_plant() -> None:
    cc = _unit("2500_CC_gas")  # CT and CA parts of the combined cycle, one unit
    assert cc.capacity_mw == pytest.approx(161.8 + 78.3)
    assert cc.heat_rate == pytest.approx(13_997_643 / 1_902_488.6)
    assert cc.vom == 3.0
    assert cc.emission_rate == pytest.approx(cc.heat_rate * 0.05306)
    steam = _unit("2500_ST_gas")
    assert steam.capacity_mw == pytest.approx(368.5 + 373 + 988.7)
    assert steam.heat_rate == pytest.approx(9_670_048 / 788_397.92)
    peaker = _unit("2500_GT_gas")
    assert peaker.capacity_mw == pytest.approx(8.1 + 16 + 16.4)
    assert peaker.heat_rate == pytest.approx(11_456 / 783)


def test_fleet_must_run_at_average_output_and_no_storage() -> None:
    fleet = _fleet()
    nuclear = sum(u.capacity_mw for u in fleet if u.fuel == "uranium")
    assert nuclear == pytest.approx((10_838_275 + 4_668_626 + 7_373_069 + 4_644_953) / 8760)
    dispatchable = sum(u.capacity_mw for u in fleet if u.fuel in ("gas", "oil", "coal"))
    g = _generators().filter(
        pl.col("energy_source").is_in(["NG", "DFO", "RFO", "KER", "JF", "BIT", "SUB", "LIG", "RC", "WC"])
    )
    assert dispatchable == pytest.approx(g["summer_mw"].sum())
    assert all(6.0 <= u.heat_rate <= 20.0 for u in fleet if u.fuel in ("gas", "oil", "coal"))


def test_pumping_is_not_netted_against_hydro() -> None:
    """A plant with conventional hydro and pumped storage: pumping (negative output) is storage, not a
    reduction of the hydro unit's output."""
    gen = pl.DataFrame(
        {
            "month": [date(2023, 1, 1)] * 2,
            "plant_id": [9, 9],
            "prime_mover": ["HY", "PS"],
            "energy_source": ["WAT", "WAT"],
            "fuel_mmbtu": [0.0, 0.0],
            "net_generation_mwh": [744_000.0, -200_000.0],
        }
    )
    fleet = build_fleet(_generators().head(0), gen)
    assert [u.name for u in fleet] == ["9_WAT"]
    assert fleet[0].capacity_mw == pytest.approx(1000.0)


def test_fleet_falls_back_to_technology_heat_rates() -> None:
    gens = pl.DataFrame(
        {
            "plant_id": [1, 1],
            "generator_id": ["a", "b"],
            "prime_mover": ["GT", "IC"],
            "energy_source": ["NG", "DFO"],
            "summer_mw": [50.0, 5.0],
        }
    )
    gen = _generation().head(0)
    fleet = {u.name: u for u in build_fleet(gens, gen)}
    assert fleet["1_GT_gas"].heat_rate == 11.0
    assert fleet["1_IC_oil"].heat_rate == 9.5


def test_calibration_recovers_known_parameters() -> None:
    units = [
        Unit("hydro", 2000, 0.0, "free", 0.0),
        Unit("cc", 6000, 7.0, "gas", 3.0),
        Unit("st", 4000, 10.5, "gas", 4.5),
        Unit("ct", 3000, 12.0, "gas", 6.0),
    ]
    rng = np.random.default_rng(0)
    load = rng.uniform(6000, 14000, 500)
    gas = rng.uniform(2, 4, 500)
    truth = StackFit(availability=0.85, imports_mw=1500.0, slope=1.2, intercept=4.0)
    price = truth.predict(units, load, {"gas": gas, "free": 0.0})
    fit = calibrate_stack(units, load, price, {"gas": gas, "free": 0.0})
    assert fit.availability == pytest.approx(0.85)
    assert fit.imports_mw == pytest.approx(1500.0)
    assert fit.slope == pytest.approx(1.2)
    assert fit.intercept == pytest.approx(4.0)


def test_availability_derates_only_fossil_units() -> None:
    units = [Unit("hydro", 1000, 0.0, "free", 0.0), Unit("cc", 1000, 7.0, "gas", 3.0)]
    fit = StackFit(availability=0.5, imports_mw=0.0, slope=1.0, intercept=0.0)
    price = fit.predict(units, [900.0, 1400.0, 1600.0], {"gas": 3.0, "free": 0.0})
    # Hydro keeps its 1,000 MW; the CC derates to 500 MW, so 1,600 MW is unserved (price cap).
    assert price.tolist() == [0.0, 24.0, 1000.0]


HAND_SET = (
    Unit("hydro", 3000, 0.0, "free", 0.0),
    Unit("wind", 600, 0.0, "free", 0.0),
    Unit("nuclear", 3300, 10.4, "uranium", 2.0),
    Unit("gas_cc_efficient", 4000, 6.9, "gas", 3.0),
    Unit("gas_cc", 5000, 7.5, "gas", 3.0),
    Unit("gas_steam", 7500, 10.5, "gas", 4.5),
    Unit("gas_ct", 4500, 12.0, "gas", 6.0),
    Unit("oil_ct", 1500, 13.5, "oil", 8.0),
)


def _walk_forward(units: tuple[Unit, ...], allow_unserved: bool = False) -> tuple[np.ndarray, np.ndarray]:
    hours = pl.read_csv(FIXTURES / "nyiso_hourly_2024_summer.csv", try_parse_dates=True).with_columns(
        pl.col("ts_utc").dt.convert_time_zone("America/New_York").dt.month().alias("month")
    )
    actual, predicted = [], []
    for test_month in (7, 8):
        train, test = hours.filter(pl.col("month") < test_month), hours.filter(pl.col("month") == test_month)

        def fuels(frame: pl.DataFrame) -> dict[str, float | np.ndarray]:
            gas = frame["henry_hub"].to_numpy()
            return {"gas": gas, "oil": 17.0, "uranium": 0.65, "free": 0.0, "coal": 2.5}

        load, price = train["load_mw"].to_numpy(), train["da_energy"].to_numpy()
        fit = calibrate_stack(units, load, price, fuels(train), allow_unserved=allow_unserved)
        predicted.append(fit.predict(units, test["load_mw"].to_numpy(), fuels(test)))
        actual.append(test["da_energy"].to_numpy())
    return np.concatenate(actual), np.concatenate(predicted)


def test_physical_calibration_tracks_shape_but_not_level_better() -> None:
    actual, eia = _walk_forward(_fleet())
    _, hand = _walk_forward(HAND_SET)
    assert actual.size == 31 * 24 * 2
    corr_eia, corr_hand = np.corrcoef(eia, actual)[0, 1], np.corrcoef(hand, actual)[0, 1]
    assert corr_eia > 0.6
    assert corr_eia > corr_hand + 0.1
    _, p = diebold_mariano(actual - eia, actual - hand, h=24, loss="absolute")
    assert p > 0.05  # absolute errors: no significant difference either way


def test_scarcity_calibration_favours_the_eia_fleet() -> None:
    actual, eia = _walk_forward(_fleet(), allow_unserved=True)
    _, hand = _walk_forward(HAND_SET, allow_unserved=True)
    assert mae(actual, eia) < mae(actual, hand)
    stat, p = diebold_mariano(actual - eia, actual - hand, h=24, loss="absolute")
    assert stat < 0
    assert p < 0.01


def test_physical_calibration_never_prices_at_the_cap() -> None:
    hours = pl.read_csv(FIXTURES / "nyiso_hourly_2024_summer.csv", try_parse_dates=True)
    fuels: dict[str, float | np.ndarray] = {
        "gas": hours["henry_hub"].to_numpy(),
        "oil": 17.0,
        "uranium": 0.65,
        "free": 0.0,
        "coal": 2.5,
    }
    load = hours["load_mw"].to_numpy()
    fit = calibrate_stack(_fleet(), load, hours["da_energy"].to_numpy(), fuels)
    assert fit.slope > 0.1
    assert fit.availability > 0.6
    cost = (fit.predict(_fleet(), load, fuels) - fit.intercept) / fit.slope
    assert cost.max() < 1000
    with pytest.raises(ValueError, match="unserved"):
        calibrate_stack(_fleet(), load * 10, hours["da_energy"].to_numpy(), fuels)
