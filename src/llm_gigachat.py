
from __future__ import annotations

import base64
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

import requests


@dataclass
class _TokenCache:
    access_token: str = ""
    expires_at_epoch: float = 0.0


_CACHE = _TokenCache()


def _auth_key_base64() -> str:
    direct = (os.getenv("GIGACHAT_AUTH_KEY") or "").strip()
    if direct:
        return direct
    cid = (os.getenv("GIGACHAT_CLIENT_ID") or "").strip()
    secret = (os.getenv("GIGACHAT_CLIENT_SECRET") or "").strip()
    if not cid or not secret:
        return ""
    raw = f"{cid}:{secret}".encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def _scope() -> str:
    return (os.getenv("GIGACHAT_SCOPE") or "GIGACHAT_API_PERS").strip()


def _base_url() -> str:
    return (os.getenv("GIGACHAT_BASE_URL") or "https://gigachat.devices.sberbank.ru").rstrip("/")


def _model() -> str:
    return (os.getenv("GIGACHAT_MODEL") or "GigaChat-2-Pro").strip()


def _ssl_verify() -> bool | str:
    """SSL verify policy for requests:
    - true/1/yes/on (default): verify using system CAs
    - false/0/no/off: disable verify (unsafe, only for local/corporate debugging)
    - path/to/ca.pem: custom CA bundle path
    """
    raw = (os.getenv("GIGACHAT_SSL_VERIFY") or "true").strip()
    low = raw.lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    return raw


def _get_access_token() -> str:
    """OAuth токен (действует ~30 минут). Кэшируем с небольшим запасом."""
    now = time.time()
    if _CACHE.access_token and now < (_CACHE.expires_at_epoch - 30):
        return _CACHE.access_token

    auth_b64 = _auth_key_base64()
    if not auth_b64:
        raise RuntimeError(
            "Не настроена авторизация GigaChat. Укажите GIGACHAT_AUTH_KEY (base64) "
            "или пару GIGACHAT_CLIENT_ID / GIGACHAT_CLIENT_SECRET в .env."
        )

    verify = _ssl_verify()
    try:
        r = requests.post(
            "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "RqUID": str(uuid.uuid4()),
                "Authorization": f"Basic {auth_b64}",
            },
            data={"scope": _scope()},
            timeout=25,
            verify=verify,
        )
    except requests.exceptions.SSLError as e:
        raise RuntimeError(
            "Ошибка SSL при запросе OAuth GigaChat. "
            "Если у вас корпоративный/self-signed сертификат, задайте в .env: "
            "GIGACHAT_SSL_VERIFY=/abs/path/to/ca_bundle.pem "
            "или временно GIGACHAT_SSL_VERIFY=false (небезопасно)."
        ) from e
    r.raise_for_status()
    body = r.json()
    token = str(body.get("access_token") or "").strip()
    expires_at = body.get("expires_at")
    if not token:
        raise RuntimeError(f"GigaChat OAuth: пустой access_token (ответ: {body})")

    # В документации встречается epoch-seconds; иногда могут отдавать ms — нормализуем.
    exp = float(expires_at) if expires_at is not None else (now + 60 * 25)
    if exp > 10_000_000_000:  # похоже на миллисекунды
        exp = exp / 1000.0

    _CACHE.access_token = token
    _CACHE.expires_at_epoch = exp
    return token


def chat_complete(*, system: str, user: str, max_tokens: int = 700, temperature: float = 0.2) -> str:
    """Один запрос в chat/completions, без стриминга."""
    token = _get_access_token()
    url = f"{_base_url()}/api/v1/chat/completions"
    verify = _ssl_verify()
    payload: dict[str, Any] = {
        "model": _model(),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    try:
        r = requests.post(
            url,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
                # X-Request-ID не обязателен, но полезен для логирования
                "X-Request-ID": str(uuid.uuid4()),
            },
            json=payload,
            timeout=60,
            verify=verify,
        )
    except requests.exceptions.SSLError as e:
        raise RuntimeError(
            "Ошибка SSL при запросе chat/completions GigaChat. "
            "Проверьте GIGACHAT_SSL_VERIFY в .env "
            "(true | false | /abs/path/to/ca_bundle.pem)."
        ) from e
    r.raise_for_status()
    body = r.json()
    try:
        return str(body["choices"][0]["message"]["content"]).strip()
    except Exception as e:
        raise RuntimeError(f"Неожиданный ответ GigaChat: {body}") from e


def build_explanation_prompt(*, hist_summary: dict[str, Any], forecast_summary: dict[str, Any]) -> tuple[str, str]:
    """Собирает (system, user) промпт для объяснения в дипломном стиле."""
    system = (
        "Ты — аналитик по данным и продуктовый аналитик. "
        "Твоя задача: кратко и строго (без выдумывания фактов) объяснить результаты анализа и прогнозирования "
        "стоимости авиабилетов при оплате криптовалютой. "
        "Если данных недостаточно — прямо так и скажи и предложи, какие данные собрать."
    )
    user = (
        "Сформируй отчёт по текущей сессии системы.\n\n"
        "## Данные анализа (по истории в БД)\n"
        f"{hist_summary}\n\n"
        "## Данные прогноза\n"
        f"{forecast_summary}\n\n"
        "Требования к ответу:\n"
        "- 5–10 коротких пунктов.\n"
        "- 1 абзац вывода: купить/подождать/отслеживать и почему.\n"
        "- 3 следующих шага для улучшения точности (данные/модели/хранилище).\n"
    )
    return system, user

