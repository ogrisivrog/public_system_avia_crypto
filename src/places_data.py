

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".cache"
CITIES_URL = "https://api.travelpayouts.com/data/ru/cities.json"
AIRPORTS_URL = "https://api.travelpayouts.com/data/ru/airports.json"
MAX_AGE_SEC = 7 * 24 * 3600


@dataclass(frozen=True)
class PlaceMatch:
    """Пункт отправления/прибытия для API (city IATA) и отображения."""

    api_code: str
    primary: str
    secondary: str
    kind: str  # "city" | "airport"

    @property
    def pick_label(self) -> str:
        if self.kind == "city":
            return f"{self.primary} — город, {self.api_code}"
        return f"{self.primary} ({self.api_code}) · {self.secondary}"


def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def _download_if_stale(url: str, filename: str) -> Path:
    path = _cache_path(filename)
    if path.exists() and (time.time() - path.stat().st_mtime) < MAX_AGE_SEC:
        return path
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    path.write_bytes(r.content)
    return path


def load_raw_datasets() -> tuple[list[dict], list[dict]]:
    cpath = _download_if_stale(CITIES_URL, "cities_ru.json")
    apath = _download_if_stale(AIRPORTS_URL, "airports_ru.json")
    cities = json.loads(cpath.read_text(encoding="utf-8"))
    airports = json.loads(apath.read_text(encoding="utf-8"))
    return cities, airports


def build_search_index() -> tuple[list[dict], list[dict], dict[str, dict]]:
    cities, airports = load_raw_datasets()
    city_by_code = {c["code"]: c for c in cities if isinstance(c, dict) and c.get("code")}
    flight_cities = [
        c
        for c in cities
        if isinstance(c, dict)
        and c.get("has_flightable_airport")
        and c.get("code")
    ]
    flight_airports = [a for a in airports if isinstance(a, dict) and a.get("flightable") and a.get("code")]
    return flight_cities, flight_airports, city_by_code


_cached_index: tuple[list[dict], list[dict], dict[str, dict]] | None = None


def get_search_index() -> tuple[list[dict], list[dict], dict[str, dict]]:
    global _cached_index
    if _cached_index is None:
        _cached_index = build_search_index()
    return _cached_index


def warm_places_cache() -> None:
    """Первичная загрузка справочника (для вызова из UI со спиннером)."""
    get_search_index()


def _score(query: str, name_ru: str, name_en: str, code: str) -> int:
    q = query.strip().lower()
    if len(q) < 2:
        return 0
    ru = (name_ru or "").lower()
    en = (name_en or "").lower()
    c = (code or "").upper()
    qu = q.upper()
    if c == qu:
        return 1000
    if ru.startswith(q) or en.startswith(q):
        return 800
    if q in ru or q in en:
        return 500
    if re.search(rf"\b{re.escape(q)}", ru):
        return 450
    return 0


def search_places(query: str, limit: int = 20) -> list[PlaceMatch]:
    q = (query or "").strip()
    if len(q) < 2:
        return []

    flight_cities, flight_airports, city_by_code = get_search_index()
    scored: list[tuple[int, PlaceMatch]] = []

    for c in flight_cities:
        code = str(c["code"])
        name_ru = str(c.get("name") or "")
        name_en = str((c.get("name_translations") or {}).get("en") or "")
        sc = _score(q, name_ru, name_en, code)
        if sc:
            scored.append(
                (
                    sc,
                    PlaceMatch(
                        api_code=code,
                        primary=name_ru,
                        secondary=name_en or code,
                        kind="city",
                    ),
                )
            )

    for a in flight_airports:
        iata = str(a["code"])
        city_code = str(a.get("city_code") or "")
        api = city_code or iata
        name_ru = str(a.get("name") or "")
        name_en = str((a.get("name_translations") or {}).get("en") or "")
        city_name = str(city_by_code.get(city_code, {}).get("name") or city_code or "")
        sc = _score(q, name_ru, name_en, iata)
        sc = max(sc, _score(q, city_name, "", city_code))
        if sc:
            scored.append(
                (
                    sc - 1,
                    PlaceMatch(
                        api_code=api,
                        primary=name_ru,
                        secondary=city_name,
                        kind="airport",
                    ),
                )
            )

    scored.sort(key=lambda x: (-x[0], x[1].primary))
    out: list[PlaceMatch] = []
    seen: set[tuple[str, str, str]] = set()
    for _, m in scored:
        key = (m.kind, m.api_code, m.primary)
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
        if len(out) >= limit:
            break
    return out
