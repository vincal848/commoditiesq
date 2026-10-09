"""Units and heat content.

Goals:
- exact unit factors within a dimension (energy, volume, mass), by definition;
- energy <-> volume/mass only through a commodity's heat content (EIA approximate
  values), never silently;
- price conversion is the inverse of quantity conversion ($/gal -> $/bbl x 42);
- heat rates convert between MMBtu/MWh and Btu/kWh;
- crack and spark spreads in their market quoting conventions.
"""

import pytest

from commoditiesq.core.units import (
    HEAT_CONTENT,
    convert,
    convert_price,
    crack_spread,
    heat_rate,
    spark_spread,
)


@pytest.mark.parametrize(
    ("value", "src", "dst", "expected"),
    [
        (1.0, "MWh", "MMBtu", 3.412141633),  # 1 kWh = 3412.141633 Btu
        (1.0, "therm", "MMBtu", 0.1),
        (1.0, "GJ", "MMBtu", 0.947817120),  # 1 Btu = 1055.05585262 J
        (1000.0, "kWh", "MWh", 1.0),
        (1.0, "bbl", "gal", 42.0),
        (1.0, "m3", "bbl", 6.289810770),  # 1 bbl = 0.158987294928 m3
        (1.0, "kbbl", "bbl", 1000.0),
        (1.0, "Bcf", "Mcf", 1e6),
        (1.0, "short_ton", "tonne", 0.90718474),
    ],
)
def test_exact_factors(value: float, src: str, dst: str, expected: float) -> None:
    assert convert(value, src, dst) == pytest.approx(expected, rel=1e-9)


def test_round_trips() -> None:
    for src, dst in (("MWh", "GJ"), ("m3", "gal"), ("tonne", "short_ton")):
        assert convert(convert(123.4, src, dst), dst, src) == pytest.approx(123.4, rel=1e-12)


def test_energy_from_volume_needs_a_commodity() -> None:
    with pytest.raises(ValueError, match="commodity"):
        convert(1.0, "bbl", "MMBtu")
    assert convert(1.0, "bbl", "MMBtu", commodity="crude") == HEAT_CONTENT["crude"][0]
    assert convert(1.0, "Mcf", "MMBtu", commodity="natgas") == pytest.approx(1.037)
    # And back: 5.8 MMBtu of crude is one barrel; 1 MWh of gas energy is ~3.29 Mcf.
    assert convert(5.8, "MMBtu", "bbl", commodity="crude") == pytest.approx(1.0)
    assert convert(1.0, "MWh", "Mcf", commodity="natgas") == pytest.approx(3.412141633 / 1.037)
    # Through a different unit of the same dimension: 42 gal of distillate is one barrel's worth.
    assert convert(42.0, "gal", "MMBtu", commodity="distillate") == pytest.approx(
        HEAT_CONTENT["distillate"][0]
    )
    with pytest.raises(ValueError, match="heat content"):
        convert(1.0, "bbl", "MMBtu", commodity="unobtainium")


def test_unknown_units_and_dimension_mismatch() -> None:
    with pytest.raises(ValueError, match="unknown unit"):
        convert(1.0, "furlong", "bbl")
    with pytest.raises(ValueError, match="commodity"):
        convert(1.0, "tonne", "MWh")


def test_price_conversion_is_inverse() -> None:
    assert convert_price(2.50, "gal", "bbl") == pytest.approx(105.0)  # $/gal -> $/bbl
    assert convert_price(3.0, "MMBtu", "therm") == pytest.approx(0.30)
    assert convert_price(3.0, "MMBtu", "MWh") == pytest.approx(3.0 * 3.412141633)
    # $/bbl of crude to $/MMBtu: divide by the heat content.
    assert convert_price(58.0, "bbl", "MMBtu", commodity="crude") == pytest.approx(58.0 / 5.8)


def test_heat_rate_units() -> None:
    assert heat_rate(7.0, "MMBtu/MWh", "Btu/kWh") == pytest.approx(7000.0)
    assert heat_rate(3412.141633, "Btu/kWh", "efficiency") == pytest.approx(1.0)  # 100% efficient
    assert heat_rate(0.5, "efficiency", "MMBtu/MWh") == pytest.approx(2 * 3.412141633)


def test_spreads_in_market_conventions() -> None:
    # 3-2-1 crack in $/bbl: (2 x RBOB + 1 x ULSD - 3 x WTI) / 3, products quoted in $/gal.
    assert crack_spread(70.0, gasoline=2.20, distillate=2.50) == pytest.approx((2 * 92.4 + 105.0 - 210.0) / 3)
    # 1-1 gasoline crack.
    assert crack_spread(70.0, gasoline=2.20, ratio=(1, 1, 0)) == pytest.approx(92.4 - 70.0)
    # Spark spread: power minus heat rate x gas, plus optional VOM and carbon.
    assert spark_spread(60.0, 3.5, heat_rate=7.5) == pytest.approx(60.0 - 26.25)
    assert spark_spread(60.0, 3.5, heat_rate=7.5, vom=3.0, carbon=20.0, emission_rate=0.4) == pytest.approx(
        60.0 - 26.25 - 3.0 - 8.0
    )
    with pytest.raises(ValueError, match="ratio"):
        crack_spread(70.0, gasoline=2.2, ratio=(3, 2, 2))
