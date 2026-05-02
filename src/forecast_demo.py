

from __future__ import annotations

import numpy as np
import pandas as pd


def history_for_chart(
    real: pd.DataFrame | None,
    last_rub: float,
    *,
    min_real: int,
    synthetic_days: int = 90,
    seed: int = 42,
) -> tuple[pd.DataFrame, str]:
    """
    Если в real достаточно точек (date, price_rub) — используем БД;
    иначе — синтетический ряд от last_rub.
    """
    if real is not None and not real.empty and len(real) >= min_real:
        out = real.copy()
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
        out["price_rub"] = pd.to_numeric(out["price_rub"], errors="coerce")
        out = out.dropna(subset=["price_rub"])
        return out.reset_index(drop=True), "ряд минимальных цен по сохранённым запросам (SQLite)"
    syn = build_synthetic_history(last_rub, days=synthetic_days, seed=seed)
    return syn, "синтетическая история (мало точек по этому маршруту в БД — сделайте несколько поисков)"


def build_synthetic_history(
    last_rub: float,
    days: int = 90,
    seed: int = 42,
) -> pd.DataFrame:
    """Синтетический ряд цены билета в RUB для иллюстрации (до накопления БД)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.008, size=days)
    level = last_rub * np.exp(np.cumsum(r))
    level = level / level[-1] * last_rub
    dates = pd.date_range(end=pd.Timestamp.utcnow().normalize(), periods=days, freq="D")
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "price_rub": level})


def naive_forecast(
    history_rub: pd.Series,
    horizon: int = 7,
    alpha: float = 0.35,
) -> tuple[pd.Series, pd.Series]:
    """
    Экспоненциальное сглаживание уровня; прогноз — последний сглаженный уровень.
    Возвращает (smoothed, forecast_future) для графика.
    """
    y = pd.to_numeric(history_rub, errors="coerce").dropna().reset_index(drop=True)
    if y.empty:
        s = pd.Series(dtype=float)
        f = pd.Series([float("nan")] * horizon)
        return s, f

    smoothed_values: list[float] = []
    level = float(y.iloc[0])
    for val in y:
        level = alpha * float(val) + (1 - alpha) * level
        smoothed_values.append(level)

    smoothed = pd.Series(smoothed_values, name="smoothed_rub")
    last = smoothed_values[-1]
    forecast = pd.Series([last] * horizon, name="forecast_rub")
    return smoothed, forecast


def seasonal_naive_forecast(
    history_rub: pd.Series,
    *,
    horizon: int = 7,
    season_len: int = 7,
) -> tuple[pd.Series, pd.Series]:
    """
    Seasonal naive: прогноз равен значениям прошлого сезонного цикла.
    """
    y = pd.to_numeric(history_rub, errors="coerce").dropna().reset_index(drop=True)
    if y.empty:
        s = pd.Series(dtype=float)
        f = pd.Series([float("nan")] * horizon)
        return s, f
    if len(y) < season_len:
        # Недостаточно истории для сезонной наивной модели.
        last = float(y.iloc[-1])
        return y.astype(float), pd.Series([last] * horizon, name="forecast_rub")

    base = y.iloc[-season_len:].reset_index(drop=True)
    vals = [float(base.iloc[i % season_len]) for i in range(horizon)]
    return y.astype(float), pd.Series(vals, name="forecast_rub")


def rolling_backtest(
    history_rub: pd.Series,
    *,
    train_min: int = 14,
    horizon: int = 1,
    alpha: float = 0.35,
    model: str = "exp_smoothing",
    season_len: int = 7,
) -> dict[str, float]:
    """
    Walk-forward оценка качества для наивного экспоненциального сглаживания.
    """
    y = pd.to_numeric(history_rub, errors="coerce").dropna().reset_index(drop=True)
    if len(y) < (train_min + horizon + 2):
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan"), "n_folds": 0}

    abs_err: list[float] = []
    sq_err: list[float] = []
    ape: list[float] = []

    for end in range(train_min, len(y) - horizon + 1):
        train = y.iloc[:end]
        actual = float(y.iloc[end + horizon - 1])
        if model == "seasonal_naive":
            _, fc = seasonal_naive_forecast(train, horizon=horizon, season_len=season_len)
        else:
            _, fc = naive_forecast(train, horizon=horizon, alpha=alpha)
        pred = float(fc.iloc[-1])
        e = actual - pred
        abs_err.append(abs(e))
        sq_err.append(e * e)
        if actual != 0:
            ape.append(abs(e) / abs(actual))

    if not abs_err:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan"), "n_folds": 0}
    return {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(sq_err))),
        "mape": float(np.mean(ape) * 100.0) if ape else float("nan"),
        "n_folds": int(len(abs_err)),
    }


def select_best_baseline(history_rub: pd.Series) -> dict[str, object]:
    """
    Сравнение baseline-моделей и выбор лучшей по MAE.
    """
    exp = rolling_backtest(
        history_rub,
        train_min=14,
        horizon=1,
        alpha=0.35,
        model="exp_smoothing",
    )
    season = rolling_backtest(
        history_rub,
        train_min=14,
        horizon=1,
        model="seasonal_naive",
        season_len=7,
    )
    exp_mae = exp.get("mae")
    season_mae = season.get("mae")
    if pd.notna(season_mae) and pd.notna(exp_mae) and float(season_mae) < float(exp_mae):
        return {"model": "seasonal_naive", "metrics": season, "all_metrics": {"exp": exp, "seasonal": season}}
    return {"model": "exp_smoothing_baseline", "metrics": exp, "all_metrics": {"exp": exp, "seasonal": season}}


def forecast_interval(forecast: pd.Series, mae: float | None) -> tuple[pd.Series, pd.Series]:
    """
    Простой доверительный коридор: прогноз ± MAE.
    """
    f = pd.to_numeric(forecast, errors="coerce")
    if mae is None or not np.isfinite(mae) or mae <= 0:
        return f.copy(), f.copy()
    m = float(mae)
    return (f - m).clip(lower=0), f + m


def recommendation_decision(
    *,
    last_price: float,
    forecast_mean: float,
    model_mae: float | None,
    risk: str,
) -> dict[str, float | str]:
    """
    Структурированное решение для логирования и UI.
    """
    if forecast_mean <= 0 or last_price <= 0:
        return {"action": "отслеживать", "delta_pct": 0.0, "confidence": 0.0, "threshold_pct": 0.0}
    delta_pct = (forecast_mean - last_price) / last_price * 100.0
    base_thr_pct = 1.5 if risk == "Консервативный" else 3.0
    err_rel_pct = (float(model_mae) / last_price * 100.0) if model_mae and model_mae > 0 else 0.0
    thr_pct = max(base_thr_pct, err_rel_pct * (1.4 if risk == "Консервативный" else 1.0))
    if delta_pct < -thr_pct:
        action = "купить"
    elif delta_pct > thr_pct:
        action = "подождать"
    else:
        action = "отслеживать"
    confidence = 0.0 if thr_pct <= 0 else min(1.0, abs(delta_pct) / (thr_pct * 1.5))
    return {
        "action": action,
        "delta_pct": float(delta_pct),
        "confidence": float(confidence),
        "threshold_pct": float(thr_pct),
    }


def recommendation_text(
    last_price: float,
    forecast_mean: float,
    model_mae: float | None,
    risk: str,
) -> str:
    """Простая рекомендация buy / wait / watch по отношению прогноза к последней цене."""
    if forecast_mean <= 0 or last_price <= 0:
        return "Недостаточно данных для рекомендации."
    rel = (forecast_mean - last_price) / last_price
    base_thr = 0.015 if risk == "Консервативный" else 0.03
    # Если ошибка модели заметная, повышаем порог для более осторожной рекомендации.
    err_rel = (float(model_mae) / last_price) if model_mae and model_mae > 0 else 0.0
    thr = max(base_thr, err_rel * (1.4 if risk == "Консервативный" else 1.0))
    if rel < -thr:
        return "Рекомендация: **купить** — демо-прогноз ниже последней цены заметнее порога."
    if rel > thr:
        return "Рекомендация: **подождать** — демо-прогноз выше последней цены."
    return "Рекомендация: **отслеживать** — прогноз близок к текущему уровню с учётом ошибки модели."
