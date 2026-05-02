"""Локальное хранилище истории поисков (SQLite) — основа для анализа и прогноза без отдельного сервера."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from . import config
from .currency import PricedOffer


def _connect() -> sqlite3.Connection:
    path = config.database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    ddl = """
    CREATE TABLE IF NOT EXISTS searches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        origin TEXT NOT NULL,
        destination TEXT NOT NULL,
        depart_date TEXT,
        return_date TEXT,
        source_label TEXT,
        btc_rub REAL,
        eth_rub REAL,
        usdt_rub REAL,
        price_rub_min REAL NOT NULL,
        price_batch_mean REAL NOT NULL,
        price_batch_max REAL NOT NULL,
        results_n INTEGER NOT NULL,
        best_btc REAL,
        best_eth REAL,
        best_usdt REAL
    );
    CREATE TABLE IF NOT EXISTS offers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        search_id INTEGER NOT NULL REFERENCES searches(id) ON DELETE CASCADE,
        price_rub REAL NOT NULL,
        price_usd REAL,
        price_btc REAL,
        price_eth REAL,
        price_usdt REAL,
        airline TEXT,
        departure_at TEXT,
        return_at TEXT,
        aviasales_url TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_searches_route_time
        ON searches(origin, destination, created_at);
    CREATE TABLE IF NOT EXISTS model_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        origin TEXT NOT NULL,
        destination TEXT NOT NULL,
        model_name TEXT NOT NULL,
        history_points INTEGER NOT NULL,
        horizon INTEGER NOT NULL,
        mae REAL,
        rmse REAL,
        mape REAL,
        risk_profile TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_model_runs_route_time
        ON model_runs(origin, destination, created_at);
    CREATE TABLE IF NOT EXISTS recommendations_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        origin TEXT NOT NULL,
        destination TEXT NOT NULL,
        model_name TEXT NOT NULL,
        risk_profile TEXT NOT NULL,
        last_price_rub REAL NOT NULL,
        forecast_mean_rub REAL NOT NULL,
        decision TEXT NOT NULL,
        confidence REAL,
        delta_pct REAL,
        threshold_pct REAL
    );
    CREATE INDEX IF NOT EXISTS idx_reco_route_time
        ON recommendations_log(origin, destination, created_at);
    """
    with _connect() as conn:
        conn.executescript(ddl)


def save_search_session(
    *,
    origin: str,
    destination: str,
    depart_date: str,
    return_date: str | None,
    source_label: str,
    btc_rub: float,
    eth_rub: float,
    usdt_rub: float,
    offers: list[PricedOffer],
) -> int:
    """Сохраняет один поиск и все варианты билетов. Возвращает id поиска."""
    if not offers:
        raise ValueError("offers пустой")
    prices_rub = [o.price_rub for o in offers]
    best = min(offers, key=lambda x: x.price_rub)
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO searches (
                origin, destination, depart_date, return_date, source_label,
                btc_rub, eth_rub, usdt_rub,
                price_rub_min, price_batch_mean, price_batch_max, results_n,
                best_btc, best_eth, best_usdt
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                origin.upper(),
                destination.upper(),
                depart_date,
                return_date,
                source_label,
                btc_rub,
                eth_rub,
                usdt_rub,
                min(prices_rub),
                float(sum(prices_rub) / len(prices_rub)),
                max(prices_rub),
                len(offers),
                best.price_btc,
                best.price_eth,
                best.price_usdt,
            ),
        )
        sid = int(cur.lastrowid)
        for o in offers:
            cur.execute(
                """
                INSERT INTO offers (
                    search_id, price_rub, price_usd, price_btc, price_eth, price_usdt,
                    airline, departure_at, return_at, aviasales_url
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    sid,
                    o.price_rub,
                    o.price_usd,
                    o.price_btc,
                    o.price_eth,
                    o.price_usdt,
                    o.airline,
                    o.departure_at,
                    o.return_at,
                    o.aviasales_url,
                ),
            )
        conn.commit()
    return sid


def load_analysis_history(limit: int = 500) -> pd.DataFrame:
    """Последние N поисков, отсортированные по времени (старые → новые) для метрик и корреляций."""
    q = """
    SELECT
        created_at AS date,
        origin,
        destination,
        price_rub_min AS price_rub,
        price_batch_mean,
        price_batch_max,
        results_n,
        best_btc AS price_btc,
        best_eth AS price_eth,
        best_usdt AS price_usdt,
        btc_rub,
        eth_rub,
        usdt_rub
    FROM searches
    ORDER BY id DESC
    LIMIT ?
    """
    with _connect() as conn:
        df = pd.read_sql_query(q, conn, params=(limit,))
    if not df.empty:
        df = df.iloc[::-1].reset_index(drop=True)
    return df


def load_route_min_series(origin: str, destination: str, limit: int = 200) -> pd.DataFrame:
    """Минимальная цена по каждому сохранённому запросу для маршрута — для прогноза."""
    q = """
    SELECT created_at AS date, price_rub_min AS price_rub
    FROM searches
    WHERE origin = ? AND destination = ?
    ORDER BY id ASC
    LIMIT ?
    """
    with _connect() as conn:
        df = pd.read_sql_query(q, conn, params=(origin.upper(), destination.upper(), limit))
    return df


def count_searches() -> int:
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) FROM searches").fetchone()
    return int(row[0]) if row else 0


def clear_all() -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM offers")
        conn.execute("DELETE FROM searches")
        conn.execute("DELETE FROM model_runs")
        conn.execute("DELETE FROM recommendations_log")
        conn.commit()


def save_model_run(
    *,
    origin: str,
    destination: str,
    model_name: str,
    history_points: int,
    horizon: int,
    mae: float,
    rmse: float,
    mape: float,
    risk_profile: str,
) -> int:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO model_runs (
                origin, destination, model_name, history_points, horizon,
                mae, rmse, mape, risk_profile
            ) VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                origin.upper(),
                destination.upper(),
                model_name,
                int(history_points),
                int(horizon),
                float(mae),
                float(rmse),
                float(mape),
                risk_profile,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def load_latest_model_runs(limit: int = 20) -> pd.DataFrame:
    q = """
    SELECT
        created_at,
        origin,
        destination,
        model_name,
        history_points,
        horizon,
        mae,
        rmse,
        mape,
        risk_profile
    FROM model_runs
    ORDER BY id DESC
    LIMIT ?
    """
    with _connect() as conn:
        return pd.read_sql_query(q, conn, params=(int(limit),))


def load_best_models_by_route(limit: int = 20) -> pd.DataFrame:
    """
    Для каждого маршрута показывает модель с лучшим средним MAE.
    """
    q = """
    SELECT
        origin,
        destination,
        model_name,
        AVG(mae) AS mae_avg,
        AVG(rmse) AS rmse_avg,
        AVG(mape) AS mape_avg,
        COUNT(*) AS runs_n
    FROM model_runs
    GROUP BY origin, destination, model_name
    """
    with _connect() as conn:
        raw = pd.read_sql_query(q, conn)
    if raw.empty:
        return raw
    raw = raw.sort_values(["origin", "destination", "mae_avg"], ascending=[True, True, True])
    best = raw.groupby(["origin", "destination"], as_index=False).first()
    best = best.sort_values(["runs_n", "mae_avg"], ascending=[False, True]).head(int(limit)).reset_index(drop=True)
    return best


def save_recommendation(
    *,
    origin: str,
    destination: str,
    model_name: str,
    risk_profile: str,
    last_price_rub: float,
    forecast_mean_rub: float,
    decision: str,
    confidence: float,
    delta_pct: float,
    threshold_pct: float,
) -> int:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO recommendations_log (
                origin, destination, model_name, risk_profile,
                last_price_rub, forecast_mean_rub, decision, confidence, delta_pct, threshold_pct
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (
                origin.upper(),
                destination.upper(),
                model_name,
                risk_profile,
                float(last_price_rub),
                float(forecast_mean_rub),
                decision,
                float(confidence),
                float(delta_pct),
                float(threshold_pct),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def load_recent_recommendations(limit: int = 20) -> pd.DataFrame:
    q = """
    SELECT
        created_at,
        origin,
        destination,
        model_name,
        risk_profile,
        last_price_rub,
        forecast_mean_rub,
        decision,
        confidence,
        delta_pct,
        threshold_pct
    FROM recommendations_log
    ORDER BY id DESC
    LIMIT ?
    """
    with _connect() as conn:
        return pd.read_sql_query(q, conn, params=(int(limit),))
