

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def metrics_series(s: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan"), "std": float("nan")}
    return {
        "min": float(s.min()),
        "max": float(s.max()),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=0)),
    }


def volatility_daily_returns(price_col: pd.Series) -> float:
    """Относительная волатильность дневных доходностей (std of pct_change)."""
    p = pd.to_numeric(price_col, errors="coerce").dropna()
    if len(p) < 3:
        return float("nan")
    r = p.pct_change().dropna()
    return float(r.std(ddof=0))


def correlation_pair(a: pd.Series, b: pd.Series) -> float:
    df = pd.DataFrame({"a": a, "b": b}).apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 3:
        return float("nan")
    return float(df["a"].corr(df["b"]))


def best_purchase_window_report(df: pd.DataFrame) -> str:
    """
    df: колонки date, price_rub, price_btc, price_eth, price_usdt (хотя бы одна цена).
    Эвристика: день с минимальной ценой в каждой «валюте» среди наблюдений.
    """
    if df is None or df.empty:
        return "Недостаточно точек в истории для отчёта (нужны повторные наблюдения или синтетика)."
    lines = []
    for col, name in [
        ("price_rub", "RUB"),
        ("price_btc", "BTC"),
        ("price_eth", "ETH"),
        ("price_usdt", "USDT"),
    ]:
        if col not in df.columns:
            continue
        sub = df[["date", col]].dropna()
        if sub.empty:
            continue
        i = sub[col].idxmin()
        row = df.loc[i]
        lines.append(f"- **{name}:** наименьшая цена на дате **{row['date']}** ({row[col]:.6g}).")
    if not lines:
        return "Нет колонок цен для сравнения."
    return "Условное «лучшее время» покупки по минимуму в доступной выборке:\n" + "\n".join(lines)


def clean_outliers_iqr(price_col: pd.Series, k: float | None = None) -> pd.Series:
    """
    Удаление выбросов по IQR; возвращает очищенный Series.
    """
    s = pd.to_numeric(price_col, errors="coerce").dropna()
    if len(s) < 8:
        return s
    kk = float(k if k is not None else config.OUTLIER_IQR_K)
    q1, q3 = np.percentile(s, [25, 75])
    iqr = q3 - q1
    if iqr <= 0:
        return s
    lo = q1 - kk * iqr
    hi = q3 + kk * iqr
    return s[(s >= lo) & (s <= hi)]


def seasonality_report(df: pd.DataFrame) -> str:
    """
    Краткий текст по недельной сезонности (на уровне даты запроса).
    """
    if df is None or df.empty or "date" not in df.columns or "price_rub" not in df.columns:
        return "Недостаточно данных для оценки сезонности."
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["price_rub"] = pd.to_numeric(d["price_rub"], errors="coerce")
    d = d.dropna(subset=["date", "price_rub"])
    if len(d) < 7:
        return "Недостаточно данных для оценки сезонности."
    d["weekday"] = d["date"].dt.day_name()
    g = d.groupby("weekday", as_index=False)["price_rub"].mean()
    if g.empty:
        return "Недостаточно данных для оценки сезонности."
    best = g.loc[g["price_rub"].idxmin()]
    worst = g.loc[g["price_rub"].idxmax()]
    return (
        "Недельная сезонность по средним ценам: "
        f"минимум в **{best['weekday']}** ({best['price_rub']:.0f} RUB), "
        f"максимум в **{worst['weekday']}** ({worst['price_rub']:.0f} RUB)."
    )


def trend_report(df: pd.DataFrame) -> str:
    """
    Краткая оценка тренда: сравнение последних 7 значений с предыдущими 7.
    """
    if df is None or df.empty or "price_rub" not in df.columns:
        return "Недостаточно данных для оценки тренда."
    s = pd.to_numeric(df["price_rub"], errors="coerce").dropna().reset_index(drop=True)
    if len(s) < 14:
        return "Недостаточно данных для оценки тренда."
    prev = float(s.iloc[-14:-7].mean())
    last = float(s.iloc[-7:].mean())
    if prev <= 0:
        return "Недостаточно данных для оценки тренда."
    rel = (last - prev) / prev
    if rel > 0.03:
        return f"Краткосрочный тренд: **рост** (последние 7 наблюдений выше предыдущих на {rel*100:.1f}%)."
    if rel < -0.03:
        return f"Краткосрочный тренд: **снижение** (последние 7 наблюдений ниже предыдущих на {abs(rel)*100:.1f}%)."
    return "Краткосрочный тренд: **боковой** (изменение в пределах +/-3%)."


def data_quality_report(df: pd.DataFrame) -> str:
    """
    Краткая оценка качества данных: пропуски, объем, маршруты.
    """
    if df is None or df.empty:
        return "Качество данных: история пуста."
    total = int(len(df))
    miss_price = int(pd.to_numeric(df.get("price_rub"), errors="coerce").isna().sum())
    miss_btc = int(pd.to_numeric(df.get("btc_rub"), errors="coerce").isna().sum()) if "btc_rub" in df.columns else total
    route_n = (
        int(df[["origin", "destination"]].dropna().drop_duplicates().shape[0])
        if {"origin", "destination"}.issubset(df.columns)
        else 0
    )
    coverage = 0.0 if total == 0 else 100.0 * (1.0 - (miss_price / total))
    return (
        f"Качество данных: наблюдений **{total}**, маршрутов **{route_n}**, "
        f"заполненность `price_rub` **{coverage:.1f}%**, пропуски BTC/RUB: **{miss_btc}**."
    )
