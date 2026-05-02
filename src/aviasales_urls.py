

from __future__ import annotations

from datetime import date
from urllib.parse import quote, urlencode


def _append_marker(url: str, marker: str | None) -> str:
    if not marker or "marker=" in url:
        return url
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}marker={quote(marker.strip(), safe='')}"


def abs_aviasales_from_api_path(link: str | None, marker: str | None = None) -> str | None:
    """
    Поле link из v3/prices_for_dates — относительный путь вида /search/...?...
    Документация: префикс https://www.aviasales.ru (рынок RU).
    """
    if not link or not str(link).strip():
        return None
    s = str(link).strip()
    if s.startswith("http://") or s.startswith("https://"):
        return _append_marker(s, marker)
    path = s if s.startswith("/") else f"/{s}"
    return _append_marker(f"https://www.aviasales.ru{path}", marker)


def build_search_url(
    origin_api_code: str,
    destination_api_code: str,
    depart: date,
    return_date: date | None,
    *,
    marker: str | None = None,
    adults: int = 1,
) -> str:
    """
    Запасной URL, если у варианта нет своего link из API.
    SPA Aviasales ожидает явный флаг is_one_way и число пассажиров.
    """
    o = origin_api_code.strip().upper()
    d = destination_api_code.strip().upper()
    d1 = depart.strftime("%Y-%m-%d")
    one_way = return_date is None
    q: dict[str, str] = {
        "adults": str(adults),
        "children": "0",
        "infants": "0",
        "is_one_way": "true" if one_way else "false",
    }
    if marker:
        q["marker"] = marker.strip()

    if one_way:
        base = f"https://www.aviasales.ru/search/{o}/{d}/{d1}"
    else:
        d2 = return_date.strftime("%Y-%m-%d")
        base = f"https://www.aviasales.ru/search/{o}/{d}/{d1}/{d2}"

    return f"{base}?{urlencode(q)}"
