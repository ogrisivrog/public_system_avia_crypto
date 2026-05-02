

from __future__ import annotations

import time
from typing import Any

import requests

_COINGECKO_URL = "https://api.coingecko.com/api/v3/simple/price"
_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_TTL_SEC = 45.0


def get_crypto_quotes() -> dict[str, dict[str, float]]:
    """
    Возвращает словарь:
      bitcoin, ethereum, tether -> { "rub": ..., "usd": ... }
    """
    now = time.monotonic()
    if _CACHE["data"] is not None and (now - float(_CACHE["ts"])) < _TTL_SEC:
        return _CACHE["data"]

    try:
        r = requests.get(
            _COINGECKO_URL,
            params={
                "ids": "bitcoin,ethereum,tether",
                "vs_currencies": "rub,usd",
            },
            timeout=20,
        )
        r.raise_for_status()
        raw = r.json()
        out: dict[str, dict[str, float]] = {}
        for coin_id, vs in raw.items():
            out[coin_id] = {
                "rub": float(vs["rub"]),
                "usd": float(vs["usd"]),
            }
        _CACHE["ts"] = now
        _CACHE["data"] = out
        return out
    except (requests.RequestException, ValueError, KeyError, TypeError):
        if _CACHE["data"] is not None:
            return _CACHE["data"]
        raise
