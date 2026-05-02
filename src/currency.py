

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from . import config
from .crypto_quotes import get_crypto_quotes


@dataclass
class PricedOffer:
    price_rub: float
    price_usd: float
    price_btc: float
    price_eth: float
    price_usdt: float
    airline: str
    route_from: str
    route_to: str
    departure_at: str | None
    return_at: str | None
    source: str
    fetched_at_utc: str
    aviasales_url: str | None = None


def _rub_to_usd(rub: float, usdt_rub: float) -> float:
    if usdt_rub <= 0:
        return 0.0
    return rub / usdt_rub


def attach_crypto_prices(
    *,
    price_rub: float,
    airline: str,
    route_from: str,
    route_to: str,
    departure_at: str | None,
    return_at: str | None,
    source: str,
    aviasales_url: str | None = None,
) -> PricedOffer:
    q = get_crypto_quotes()
    btc_rub = q["bitcoin"]["rub"]
    eth_rub = q["ethereum"]["rub"]
    usdt_rub = q["tether"]["rub"]

    pr = round(price_rub, config.ROUND_FIAT)
    usd = round(_rub_to_usd(pr, usdt_rub), config.ROUND_FIAT)
    fetched = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return PricedOffer(
        price_rub=pr,
        price_usd=usd,
        price_btc=round(pr / btc_rub, config.ROUND_CRYPTO) if btc_rub else 0.0,
        price_eth=round(pr / eth_rub, config.ROUND_CRYPTO) if eth_rub else 0.0,
        price_usdt=round(pr / usdt_rub, config.ROUND_CRYPTO) if usdt_rub else 0.0,
        airline=airline,
        route_from=route_from.upper(),
        route_to=route_to.upper(),
        departure_at=departure_at,
        return_at=return_at,
        source=source,
        fetched_at_utc=fetched,
        aviasales_url=aviasales_url,
    )


def offer_to_row(o: PricedOffer) -> dict:
    row = {
        "Цена, RUB": o.price_rub,
        "Цена, USD (через USDT)": o.price_usd,
        "BTC": o.price_btc,
        "ETH": o.price_eth,
        "USDT": o.price_usdt,
        "Авиакомпания": o.airline,
        "Маршрут": f"{o.route_from} → {o.route_to}",
        "Вылет": o.departure_at or "—",
        "Возврат": o.return_at or "—",
        "Источник цены": o.source,
        "Время запроса (UTC)": o.fetched_at_utc,
    }
    if o.aviasales_url:
        row["Поиск на Aviasales"] = o.aviasales_url
    return row
