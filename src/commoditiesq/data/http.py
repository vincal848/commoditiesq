"""Minimal HTTP GET with retry and backoff (standard library only)."""

import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping

_RETRY_STATUS = {429, 500, 502, 503, 504}
_HEADERS = {"User-Agent": "commoditiesq (+https://github.com/vincal848/commoditiesq)"}


def get(
    url: str, params: Mapping[str, str] | None = None, retries: int = 4, timeout: float = 60
) -> bytes | None:
    """GET `url`. Returns None on 404; retries timeouts, 429 and 5xx with exponential backoff."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers=_HEADERS)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body: bytes = response.read()
                return body
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code not in _RETRY_STATUS or attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")
