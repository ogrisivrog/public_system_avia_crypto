

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass
from typing import Any

import requests

from . import config
from .aviasales_urls import abs_aviasales_from_api_path


@dataclass
class RawFlight:
    price_rub: float
    airline: str
    departure_at: str | None
    return_at: str | None
    """Прямая ссылка из API или None — тогда подставляется общий URL поиска."""
    aviasales_url: str | None = None


def normalize_api_date(date_str: str) -> str:
    """Для API: YYYY-MM-DD или YYYY-MM (как в документации Travelpayouts)."""
    s = date_str.strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    if len(s) >= 7:
        return s[:7]
    return s


def _mock_flights(origin: str, destination: str, depart_date: str) -> list[RawFlight]:
    seed = int(hashlib.sha256(f"{origin}|{destination}|{depart_date}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    n = min(8, config.MAX_FLIGHT_RESULTS)
    carriers = ["SU", "S7", "DP", "U6", "FV", "N4", "YC", "RT"]
    out: list[RawFlight] = []
    base = rng.uniform(6_000, 55_000)
    for i in range(n):
        price = round(base * rng.uniform(0.85, 1.25), -1)
        out.append(
            RawFlight(
                price_rub=price,
                airline=rng.choice(carriers),
                departure_at=f"{normalize_api_date(depart_date)[:7]}-{rng.randint(1, 28):02d}T{rng.randint(6, 20):02d}:00:00Z",
                return_at=None,
                aviasales_url=None,
            )
        )
    out.sort(key=lambda x: x.price_rub)
    return out


def _parse_cheap_response(data: dict[str, Any], destination: str) -> list[RawFlight]:
    """Разбор v1/prices/cheap: data[dest][index] — часто один вариант на ключ."""
    if not data:
        return []
    block = data.get(destination.upper()) or next(iter(data.values()), None)
    if not isinstance(block, dict):
        return []
    flights: list[RawFlight] = []
    for _, item in block.items():
        if not isinstance(item, dict):
            continue
        try:
            price = float(item["price"])
        except (KeyError, TypeError, ValueError):
            continue
        flights.append(
            RawFlight(
                price_rub=price,
                airline=str(item.get("airline") or "—"),
                departure_at=item.get("departure_at"),
                return_at=item.get("return_at"),
                aviasales_url=None,
            )
        )
    flights.sort(key=lambda x: x.price_rub)
    return flights[: config.MAX_FLIGHT_RESULTS]


def _parse_v3_item(item: dict[str, Any], marker: str | None) -> RawFlight | None:
    try:
        price = float(item["price"])
    except (KeyError, TypeError, ValueError):
        return None
    return RawFlight(
        price_rub=price,
        airline=str(item.get("airline") or "—"),
        departure_at=item.get("departure_at"),
        return_at=item.get("return_at"),
        aviasales_url=abs_aviasales_from_api_path(item.get("link"), marker),
    )


def _get_with_retries(
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, str],
    timeout: int,
) -> requests.Response:
    last_ex: Exception | None = None
    for attempt in range(config.API_RETRY_COUNT):
        try:
            return requests.get(url, headers=headers, params=params, timeout=timeout)
        except requests.RequestException as ex:
            last_ex = ex
            if attempt < config.API_RETRY_COUNT - 1:
                time.sleep(config.API_RETRY_BACKOFF_SEC * (2**attempt))
    raise requests.RequestException(str(last_ex)) from last_ex


def _search_v3(
    origin: str,
    destination: str,
    depart_date: str,
    return_date: str | None,
    token: str,
    marker: str | None,
) -> list[RawFlight]:
    """
    GET aviasales/v3/prices_for_dates — data: массив вариантов, у каждого свой link.
    """
    params: dict[str, str] = {
        "origin": origin.strip().upper(),
        "destination": destination.strip().upper(),
        "departure_at": normalize_api_date(depart_date),
        "unique": "false",
        "sorting": "price",
        "direct": "false",
        "cy": "rub",
        "limit": str(config.PRICES_V3_PAGE_SIZE),
        "market": "ru",
    }
    if return_date and return_date.strip():
        params["return_at"] = normalize_api_date(return_date)
        params["one_way"] = "false"
    else:
        params["one_way"] = "true"

    url = "https://api.travelpayouts.com/aviasales/v3/prices_for_dates"
    headers = {
        "x-access-token": token,
        "Accept-Encoding": "gzip, deflate",
    }

    collected: list[RawFlight] = []
    seen: set[tuple[float, str, str | None]] = set()

    for page in range(1, config.PRICES_V3_MAX_PAGES + 1):
        params["page"] = str(page)
        r = _get_with_retries(url, headers=headers, params=params, timeout=35)
        r.raise_for_status()
        body = r.json()
        if not body.get("success"):
            err = body.get("error") or "unknown error"
            raise RuntimeError(f"Travelpayouts v3: {err}")

        chunk = body.get("data")
        if not isinstance(chunk, list) or not chunk:
            break

        for raw in chunk:
            if not isinstance(raw, dict):
                continue
            fl = _parse_v3_item(raw, marker)
            if fl is None:
                continue
            key = (fl.price_rub, fl.airline, fl.departure_at)
            if key in seen:
                continue
            seen.add(key)
            collected.append(fl)
            if len(collected) >= config.MAX_FLIGHT_RESULTS:
                return collected

        if len(chunk) < config.PRICES_V3_PAGE_SIZE:
            break

    return collected


def _search_v1_cheap(
    origin: str,
    destination: str,
    depart_date: str,
    return_date: str | None,
    token: str,
) -> list[RawFlight]:
    params: dict[str, str] = {
        "origin": origin.strip().upper(),
        "destination": destination.strip().upper(),
        "depart_date": normalize_api_date(depart_date),
        "currency": "rub",
    }
    if return_date and return_date.strip():
        params["return_date"] = normalize_api_date(return_date)

    r = _get_with_retries(
        "https://api.travelpayouts.com/v1/prices/cheap",
        headers={"x-access-token": token, "Accept-Encoding": "gzip, deflate"},
        params=params,
        timeout=25,
    )
    r.raise_for_status()
    body = r.json()
    if not body.get("success"):
        err = body.get("error") or "unknown error"
        raise RuntimeError(f"Travelpayouts v1: {err}")

    return _parse_cheap_response(body.get("data") or {}, destination)


def search_flights(
    origin: str,
    destination: str,
    depart_date: str,
    return_date: str | None,
    *,
    token: str | None = None,
    marker: str | None = None,
) -> tuple[list[RawFlight], str]:
    """
    Сначала v3 (несколько вариантов + рабочие ссылки), при пустом ответе — v1/cheap, без токена — мок.
    """
    token = (token or config.TRAVELPAYOUTS_TOKEN or "").strip()
    marker = (marker if marker is not None else config.AVIASALES_MARKER)
    marker = (marker or "").strip() or None

    if not token:
        return _mock_flights(origin, destination, depart_date), "mock"

    try:
        flights = _search_v3(origin, destination, depart_date, return_date, token, marker)
        if flights:
            return flights, "Travelpayouts Aviasales API v3 (prices_for_dates)"
    except (requests.RequestException, RuntimeError, ValueError, TypeError):
        pass

    try:
        flights = _search_v1_cheap(origin, destination, depart_date, return_date, token)
        if flights:
            return flights, "Travelpayouts v1/prices/cheap (запасной режим)"
    except requests.RequestException:
        return _mock_flights(origin, destination, depart_date), "mock (сеть/API недоступны, симулятор)"

    return _mock_flights(origin, destination, depart_date), "mock (API без данных, симулятор)"

