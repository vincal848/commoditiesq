"""European day-ahead power prices from Energy-Charts (Fraunhofer ISE), keyless.

Only zones whose prices Energy-Charts publishes under CC BY 4.0 (from
Bundesnetzagentur | SMARD.de) are served; the rest are licensed for private
and internal use only. Attribution: "Bundesnetzagentur | SMARD.de, via
Energy-Charts.info". The public API allows two price requests a minute, so a
query is fetched in one request per zone.
"""

import json
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

import polars as pl

from ...instruments.power import BIDDING_ZONES
from .. import http
from ..datasets import PowerLmpQuery
from ..fetcher import Fetcher, Raw, register

URL = "https://api.energy-charts.info/price"
ATTRIBUTION = "Bundesnetzagentur | SMARD.de, via Energy-Charts.info (CC BY 4.0)"
OPEN_ZONES = ("AT", "BE", "CH", "CZ", "DE-LU", "DE-AT-LU", "DK1", "DK2", "FR", "HU", "IT-North", "NL",
              "NO2", "PL", "SE4", "SI")  # fmt: skip
_BERLIN = ZoneInfo("Europe/Berlin")


@register
class EnergyChartsPrices(Fetcher[PowerLmpQuery]):
    """Day-ahead prices for one bidding zone (query.iso, e.g. DE-LU); market DA only."""

    dataset = "power_lmp"
    vendor = "energy_charts"
    query_type = PowerLmpQuery

    def extract(self, query: PowerLmpQuery) -> Raw:
        if query.iso not in OPEN_ZONES:
            raise ValueError(
                f"Energy-Charts prices for {query.iso!r} are not CC BY licensed (private use only); "
                f"open zones: {', '.join(OPEN_ZONES)}"
            )
        if query.market != "DA":
            raise ValueError("Energy-Charts serves day-ahead prices only (market='DA')")
        params = {"bzn": query.iso, "start": query.start.isoformat(), "end": query.end.isoformat()}
        body = http.get(URL, params=params)
        return {} if body is None else {query.iso: body}

    def transform(self, raw: Raw, query: PowerLmpQuery) -> pl.DataFrame:
        if query.iso not in raw:
            return self.empty()
        data = json.loads(raw[query.iso])
        seconds = pl.Series("ts_utc", data["unix_seconds"], dtype=pl.Int64)
        ts = pl.from_epoch(seconds, time_unit="s").dt.cast_time_unit("us").dt.replace_time_zone("UTC")
        step = int(seconds.diff().drop_nulls().min() or 3600) // 60  # type: ignore[arg-type]
        tz = BIDDING_ZONES[query.iso].tz if query.iso in BIDDING_ZONES else "Europe/Berlin"
        # The auction for delivery day D clears around noon CET on D-1; results are out by 13:00.
        local_days = ts.dt.convert_time_zone(tz).dt.date()
        stamps = [
            datetime.combine(d - timedelta(days=1), time(13), _BERLIN).astimezone(UTC) for d in local_days
        ]
        price = pl.Series(data["price"], dtype=pl.Float64)
        return pl.DataFrame(
            {
                "ts_utc": ts,
                "iso": query.iso,
                "node": query.iso,
                "market": "DA",
                "interval_minutes": pl.Series([step] * ts.len(), dtype=pl.Int32),
                "lmp": price,
                "energy": price,
                "congestion": pl.Series([None] * ts.len(), dtype=pl.Float64),
                "loss": pl.Series([None] * ts.len(), dtype=pl.Float64),
                "source": "energy_charts",
                "unit": "EUR/MWh",
                "currency": "EUR",
                "available_utc": pl.Series(stamps, dtype=pl.Datetime("us", "UTC")),
            }
        ).drop_nulls("lmp")
