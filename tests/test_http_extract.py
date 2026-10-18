"""The network half of the data layer, offline.

Goals:
- http.get returns the body, None on 404, retries 429/5xx and connection errors with
  exponential backoff, and raises at once on other errors or after the last retry;
- each fetcher's extract asks the vendor for exactly what the query says (URL and parameters),
  skips answers that are not there, and cq.get turns the recorded responses into a valid frame.
"""

import gzip
import io
import urllib.error
import urllib.parse
from datetime import date
from pathlib import Path
from typing import Any

import pytest

import commoditiesq as cq
from commoditiesq.data import http

FIXTURES = Path(__file__).parent / "fixtures"


# --- http.get ------------------------------------------------------------------------------------


class _Response(io.BytesIO):
    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _serve(monkeypatch: pytest.MonkeyPatch, outcomes: list[object]) -> tuple[list[Any], list[float]]:
    """urlopen yields each outcome in turn: bytes are a 200 body, an exception is raised."""
    requests: list[Any] = []
    sleeps: list[float] = []

    def urlopen(request: Any, timeout: float) -> _Response:
        requests.append(request)
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, bytes)
        return _Response(outcome)

    monkeypatch.setattr("commoditiesq.data.http.urllib.request.urlopen", urlopen)
    monkeypatch.setattr("commoditiesq.data.http.time.sleep", sleeps.append)
    return requests, sleeps


def _error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://x.test", code, "error", None, None)  # type: ignore[arg-type]


def test_get_returns_the_body_with_params_and_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    requests, sleeps = _serve(monkeypatch, [b"ok"])
    assert http.get("https://x.test/a", {"id": "DHHNGSP", "q": "a b"}) == b"ok"
    url = requests[0].full_url
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(url).query) == {"id": ["DHHNGSP"], "q": ["a b"]}
    assert requests[0].get_header("User-agent").startswith("commoditiesq")
    assert sleeps == []


def test_get_returns_none_on_404(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, [_error(404)])
    assert http.get("https://x.test") is None


def test_get_retries_transient_errors_with_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    _, sleeps = _serve(monkeypatch, [_error(503), urllib.error.URLError("reset"), _error(429), b"ok"])
    assert http.get("https://x.test") == b"ok"
    assert sleeps == [1, 2, 4]


def test_get_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    _, sleeps = _serve(monkeypatch, [_error(400)])
    with pytest.raises(urllib.error.HTTPError):
        http.get("https://x.test")
    assert sleeps == []  # a client error is not retried
    _, sleeps = _serve(monkeypatch, [_error(502)] * 3)
    with pytest.raises(urllib.error.HTTPError):
        http.get("https://x.test", retries=3)
    assert sleeps == [1, 2]
    _serve(monkeypatch, [TimeoutError()] * 2)
    with pytest.raises(TimeoutError):
        http.get("https://x.test", retries=2)


# --- extract, through cq.get ---------------------------------------------------------------------


def _route(
    monkeypatch: pytest.MonkeyPatch, answer: dict[str, bytes | None]
) -> list[tuple[str, dict[str, str]]]:
    """Fake http.get: the first `answer` key found in the URL decides the body (None: a 404)."""
    calls: list[tuple[str, dict[str, str]]] = []

    def get(url: str, params: dict[str, str] | None = None, **_: object) -> bytes | None:
        calls.append((url, dict(params or {})))
        for key, body in answer.items():
            if key in url:
                return body
        raise AssertionError(f"unexpected request {url}")

    monkeypatch.setattr(http, "get", get)
    return calls


def test_noaa_ghcnh_one_file_per_station_year(monkeypatch: pytest.MonkeyPatch) -> None:
    body = (FIXTURES / "ghcnh_USW00094728_2025.psv").read_bytes()
    calls = _route(monkeypatch, {"USW00094728_2025": body, "USW00094728_2024": None, "NOPE": None})
    df = cq.get("weather_obs", "noaa", cache=False, start="2024-12-31", end="2025-01-01",
                stations=["USW00094728", "NOPE"])  # fmt: skip
    urls = [u for u, _ in calls]
    assert len(urls) == 4  # two stations x two years
    assert all(u.endswith(".psv") for u in urls)
    assert set(df["station"]) == {"USW00094728"}


def test_cftc_asks_for_each_market_over_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _route(monkeypatch, {"publicreporting.cftc.gov": (FIXTURES / "cftc_067651.json").read_bytes()})
    df = cq.get(
        "cot_positions", "cftc", cache=False, start="2026-09-01", end="2026-09-30", markets=["067651"]
    )
    ((_, params),) = calls
    assert "cftc_contract_market_code='067651'" in params["$where"]
    assert "between '2026-09-01T00:00:00' and '2026-09-30T00:00:00'" in params["$where"]
    assert params["$order"] == "report_date_as_yyyy_mm_dd"
    assert df.height > 0


def test_open_meteo_asks_for_every_lead(monkeypatch: pytest.MonkeyPatch) -> None:
    from commoditiesq.data.datasets import Location

    calls = _route(monkeypatch, {"open-meteo.com": (FIXTURES / "open_meteo_nyc.json").read_bytes()})
    nyc = Location("NYC", 40.78, -73.97)
    df = cq.get("weather_forecast", "open_meteo", cache=False, start="2025-01-01", end="2025-01-01",
                locations=[nyc], max_lead_days=2)  # fmt: skip
    ((_, params),) = calls
    hourly = params["hourly"].split(",")
    assert any(h.endswith("_previous_day2") for h in hourly)
    assert not any(h.endswith("_previous_day3") for h in hourly)
    assert (params["latitude"], params["longitude"], params["timezone"]) == ("40.78", "-73.97", "UTC")
    assert df.height > 0
    with pytest.raises(ValueError, match="0-7"):
        cq.get("weather_forecast", "open_meteo", cache=False, start="2025-01-01", end="2025-01-01",
               locations=[nyc], max_lead_days=8)  # fmt: skip


def test_cpc_one_file_per_year_and_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    heating = gzip.decompress((FIXTURES / "cpc_2010_UtilityGas.Heating.txt.gz").read_bytes())
    calls = _route(monkeypatch, {"2010/UtilityGas.Heating": heating, "2011/UtilityGas.Heating": None})
    df = cq.get("degree_days", "noaa_cpc", cache=False, start="2010-12-01", end="2011-01-31",
                weighting="UtilityGas", variables=["hdd"])  # fmt: skip
    assert [u.split("daily_data/")[1] for u, _ in calls] == [
        "2010/UtilityGas.Heating.txt",
        "2011/UtilityGas.Heating.txt",
    ]
    assert max(df["date"].to_list()) <= date(2010, 12, 31)  # 2011 was not there


def test_energy_charts_one_request_per_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    body = (FIXTURES / "energy_charts_DE-LU_2026-09-28.json").read_bytes()
    calls = _route(monkeypatch, {"energy-charts.info": body})
    df = cq.get(
        "power_lmp",
        "energy_charts",
        cache=False,
        start="2026-09-28",
        end="2026-09-28",
        iso="DE-LU",
        market="DA",
    )
    assert calls == [
        ("https://api.energy-charts.info/price", {"bzn": "DE-LU", "start": "2026-09-28", "end": "2026-09-28"})
    ]
    assert df.height > 0
