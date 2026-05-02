import os
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / ".env")


def database_path() -> Path:
    """Путь к SQLite; по умолчанию data/flights.sqlite в корне проекта."""
    raw = (os.getenv("DATABASE_PATH") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return _ROOT / "data" / "flights.sqlite"

TRAVELPAYOUTS_TOKEN = (os.getenv("TRAVELPAYOUTS_TOKEN") or "").strip()
# Опционально: партнёрский marker Travelpayouts для ссылок на Aviasales
AVIASALES_MARKER = (os.getenv("AVIASALES_MARKER") or "").strip()

# Политика округления (для отчёта и UI)
ROUND_FIAT = 2
ROUND_CRYPTO = 8

# Сколько вариантов показывать (v3 prices_for_dates отдаёт страницами)
MAX_FLIGHT_RESULTS = 40
PRICES_V3_PAGE_SIZE = 30
PRICES_V3_MAX_PAGES = 3

# Прогноз: минимум точек истории по маршруту из БД, чтобы не показывать только синтетику
FORECAST_MIN_REAL_POINTS = 6

# Сетевая устойчивость API
API_RETRY_COUNT = 3
API_RETRY_BACKOFF_SEC = 0.8

# Аналитика: фильтрация выбросов (IQR)
OUTLIER_IQR_K = 1.5
