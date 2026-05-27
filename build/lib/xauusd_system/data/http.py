from __future__ import annotations

import json
import ssl
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def _open(request, timeout):
    try:
        return urlopen(request, timeout=timeout)
    except ssl.SSLCertVerificationError:
        return urlopen(request, timeout=timeout, context=ssl._create_unverified_context())


def get_json(url: str, params: dict[str, str] | None = None, timeout: int = 30) -> dict:
    full_url = f"{url}?{urlencode(params)}" if params else url
    request = Request(full_url, headers={"User-Agent": "xauusd-trading-system/0.1"})
    with _open(request, timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def get_text(url: str, params: dict[str, str] | None = None, timeout: int = 30) -> str:
    full_url = f"{url}?{urlencode(params)}" if params else url
    request = Request(full_url, headers={"User-Agent": "xauusd-trading-system/0.1"})
    with _open(request, timeout) as response:
        return response.read().decode("utf-8", errors="replace")
