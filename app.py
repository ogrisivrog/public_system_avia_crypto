

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src import config, database
from src.analysis_demo import (
    best_purchase_window_report,
    clean_outliers_iqr,
    correlation_pair,
    data_quality_report,
    metrics_series,
    seasonality_report,
    trend_report,
    volatility_daily_returns,
)
from src.aviasales_urls import build_search_url
from src.crypto_quotes import get_crypto_quotes
from src.currency import attach_crypto_prices, offer_to_row
from src.flight_search import search_flights
from src.forecast_demo import (
    forecast_interval,
    history_for_chart,
    naive_forecast,
    recommendation_decision,
    recommendation_text,
    rolling_backtest,
    select_best_baseline,
    seasonal_naive_forecast,
)
from src.llm_gigachat import build_explanation_prompt, chat_complete
from src.places_data import search_places, warm_places_cache

st.set_page_config(page_title="Авиабилеты и крипта — демо", layout="wide")

st.title("Система анализа и прогнозирования стоимости перелётов (оплата криптовалютой)")
st.caption(
    "Поиск как на авиасайте: города и аэропорты с подсказками (данные Travelpayouts), "
    "цены через Data API, ссылки на актуальный поиск на Aviasales."
)


def _render_place_block(title: str, prefix: str) -> str | None:
    st.markdown(f"**{title}**")
    q = st.text_input(
        "Введите город или аэропорт",
        key=f"{prefix}_q",
        placeholder="Например: Москва, Санкт, Пулково, MOW…",
        label_visibility="collapsed",
    )
    if len(q) >= 2:
        matches = search_places(q, limit=15)
        if matches:
            st.caption("Подсказки — нажмите на вариант:")
            cols = st.columns(3)
            for i, m in enumerate(matches):
                with cols[i % 3]:
                    if st.button(m.pick_label, key=f"{prefix}_pick_{i}"):
                        st.session_state[f"{prefix}_code"] = m.api_code
                        st.session_state[f"{prefix}_label"] = m.pick_label
        else:
            st.warning("Ничего не найдено — попробуйте другой запрос или код IATA.")

    code = st.session_state.get(f"{prefix}_code")
    label = st.session_state.get(f"{prefix}_label")
    if code:
        st.success(f"Выбрано: **{label}** → для API: **{code}**")
        if st.button("Сбросить выбор", key=f"{prefix}_reset"):
            st.session_state.pop(f"{prefix}_code", None)
            st.session_state.pop(f"{prefix}_label", None)
            st.rerun()
    return code


if not st.session_state.get("_places_warmed"):
    with st.spinner("Первичная загрузка справочника городов и аэропортов (нужен интернет, один раз до ~30 с)…"):
        warm_places_cache()
    st.session_state._places_warmed = True

database.init_db()

with st.sidebar:
    st.header("Настройки")
    st.radio(
        "Тип билета",
        ["Эконом (демо-логика одинакова)", "Бизнес (заглушка)"],
        help="В полной версии — отдельные правила и множитель цены.",
    )
    risk = st.selectbox("Уровень риска рекомендаций", ["Консервативный", "Агрессивный"])
    st.divider()
    st.markdown(
        "Токен **Travelpayouts** задаётся в `.env` (`TRAVELPAYOUTS_TOKEN`). "
        "Опционально: `AVIASALES_MARKER` для партнёрских ссылок."
    )
    if config.TRAVELPAYOUTS_TOKEN:
        st.success("Токен Data API найден — запрашиваются реальные цены (если есть в выдаче API).")
    else:
        st.info("Токен не задан — для билетов используется симуляция.")
    st.divider()
    st.caption("История поисков хранится локально в SQLite (папка `data/`).")
    try:
        n_db = database.count_searches()
        st.metric("Сохранённых поисков", n_db)
    except Exception:
        pass
    if st.checkbox("Подтвердить удаление всей истории в БД", key="confirm_db_clear"):
        if st.button("Удалить историю", type="primary"):
            database.clear_all()
            st.success("История очищена.")
            st.rerun()

st.subheader("Параметры перелёта")

c1, c2 = st.columns(2)
with c1:
    origin_code = _render_place_block("Откуда", "origin")
with c2:
    dest_code = _render_place_block("Куда", "dest")

d1, d2 = st.columns(2)
with d1:
    depart = st.date_input("Туда", value=date.today() + timedelta(days=14), format="DD.MM.YYYY")
with d2:
    round_trip = st.checkbox("Обратный билет", value=False)
    ret: date | None = None
    if round_trip:
        ret = st.date_input("Обратно", value=depart + timedelta(days=7), format="DD.MM.YYYY")

search = st.button("Найти билеты и пересчитать в крипту", type="primary")

origin_api = origin_code or ""
dest_api = dest_code or ""

if search:
    if not origin_api or not dest_api:
        st.error("Выберите пункт отправления и назначения из подсказок.")
    elif round_trip and ret is not None and ret < depart:
        st.error("Дата возврата не может быть раньше даты вылета.")
    else:
        try:
            depart_s = depart.isoformat()
            ret_s = ret.isoformat() if ret else None
            flights, src_label = search_flights(
                origin_api,
                dest_api,
                depart_s,
                ret_s,
            )
            quotes = get_crypto_quotes()
            st.session_state.last_quotes = quotes
            st.session_state.last_source = src_label

            aviasales_url = build_search_url(
                origin_api,
                dest_api,
                depart,
                ret,
                marker=config.AVIASALES_MARKER or None,
            )

            rows = []
            offers = []
            for f in flights:
                row_url = f.aviasales_url or aviasales_url
                o = attach_crypto_prices(
                    price_rub=f.price_rub,
                    airline=f.airline,
                    route_from=origin_api,
                    route_to=dest_api,
                    departure_at=f.departure_at,
                    return_at=f.return_at,
                    source=src_label,
                    aviasales_url=row_url,
                )
                offers.append(o)
                rows.append(offer_to_row(o))

            st.session_state.last_table = pd.DataFrame(rows)
            st.session_state.last_offers = offers
            st.session_state.last_aviasales_url = aviasales_url

            try:
                database.save_search_session(
                    origin=origin_api,
                    destination=dest_api,
                    depart_date=depart_s,
                    return_date=ret_s,
                    source_label=src_label,
                    btc_rub=float(quotes["bitcoin"]["rub"]),
                    eth_rub=float(quotes["ethereum"]["rub"]),
                    usdt_rub=float(quotes["tether"]["rub"]),
                    offers=offers,
                )
            except Exception as ex:
                st.warning(f"Не удалось сохранить поиск в локальную БД: {ex}")
        except Exception as e:
            st.error(f"Ошибка запроса: {e}")

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("1) Поиск и пересчёт")
    if st.session_state.get("last_aviasales_url"):
        st.link_button(
            "Открыть тот же маршрут на Aviasales.ru",
            st.session_state.last_aviasales_url,
            type="secondary",
        )
    if st.session_state.get("last_table") is not None:
        tbl = st.session_state.last_table
        cc = {}
        if "Поиск на Aviasales" in tbl.columns:
            cc["Поиск на Aviasales"] = st.column_config.LinkColumn(
                "Aviasales",
                display_text="Открыть",
            )
        st.dataframe(tbl, use_container_width=True, column_config=cc, hide_index=True)
        n = len(st.session_state.get("last_offers") or [])
        st.caption(
            f"Вариантов в таблице: **{n}**. Источник цен: **{st.session_state.get('last_source', '—')}**"
        )
        csv_bytes = tbl.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Скачать таблицу (CSV)",
            data=csv_bytes,
            file_name="offers.csv",
            mime="text/csv",
            key="dl_csv_offers",
        )
    else:
        st.write("Заполните форму выше и нажмите «Найти…».")

with col_b:
    st.subheader("Котировки (CoinGecko)")
    if st.session_state.get("last_quotes"):
        q = st.session_state.last_quotes
        st.json(
            {
                "BTC/RUB": q["bitcoin"]["rub"],
                "ETH/RUB": q["ethereum"]["rub"],
                "USDT/RUB": q["tether"]["rub"],
                "USDT/USD≈": q["tether"]["usd"],
            }
        )
    else:
        st.write("Котировки появятся после поиска.")
        if st.button("Обновить котировки"):
            st.session_state.last_quotes = get_crypto_quotes()
            st.rerun()

st.divider()
st.subheader("2) Анализ (по сохранённой истории)")
try:
    hist = database.load_analysis_history()
except Exception as e:
    hist = pd.DataFrame()
    st.warning(f"Не удалось прочитать БД: {e}")
if not hist.empty:
    clean_rub = clean_outliers_iqr(hist["price_rub"])
    m_rub = metrics_series(clean_rub)
    dropped = int(len(hist["price_rub"].dropna()) - len(clean_rub))
    st.markdown(
        f"**Метрики по лучшей цене в каждом поиске (RUB, min по выдаче, после фильтрации выбросов):** "
        f"min {m_rub['min']:.0f}, max {m_rub['max']:.0f}, среднее {m_rub['mean']:.0f}, σ {m_rub['std']:.0f}."
    )
    if dropped > 0:
        st.caption(f"Для устойчивости анализа исключено выбросов: **{dropped}**.")
    if "results_n" in hist.columns and not hist["results_n"].isna().all():
        last = hist.iloc[-1]
        try:
            st.caption(
                f"Последний запрос: **{int(last['results_n'])}** вариантов в выдаче; "
                f"лучшая цена {last['price_rub']:.0f} RUB, максимум в списке {last['price_batch_max']:.0f} RUB, "
                f"среднее по списку {last['price_batch_mean']:.0f} RUB."
            )
        except (TypeError, ValueError, KeyError):
            pass
    if "btc_rub" in hist.columns and len(hist) >= 3:
        vol_btc = volatility_daily_returns(hist["btc_rub"])
        corr = correlation_pair(hist["price_rub"], hist["btc_rub"])
        st.markdown(
            f"**Волатильность** дневных изменений BTC/RUB (по сохранённым поискам): {vol_btc:.4f}. "
            f"**Корреляция** лучшей цены билета и BTC/RUB: {corr:.3f}."
        )
    st.markdown(best_purchase_window_report(hist))
    st.markdown(seasonality_report(hist))
    st.markdown(trend_report(hist))
    st.markdown(data_quality_report(hist))
    st.caption(
        "Данные из локальной SQLite; при миграции на PostgreSQL/TimescaleDB — тот же SQL-подход с ETL и retention."
    )
else:
    st.write("История пуста — выполните поиск: результаты сохранятся в локальную базу.")

st.divider()
st.subheader("3) Прогноз и рекомендация")
if st.session_state.get("last_offers"):
    last_rub = min(o.price_rub for o in st.session_state.last_offers)
    seed_src = hash(f"{origin_api}|{dest_api}") % 2**32
    try:
        real_route = database.load_route_min_series(origin_api, dest_api) if origin_api and dest_api else pd.DataFrame()
    except Exception:
        real_route = pd.DataFrame()
    syn, hist_note = history_for_chart(
        real_route if not real_route.empty else None,
        last_rub,
        min_real=config.FORECAST_MIN_REAL_POINTS,
        seed=seed_src,
    )
    selected = select_best_baseline(syn["price_rub"])
    bt_exp = selected["all_metrics"]["exp"]  # type: ignore[index]
    bt_season = selected["all_metrics"]["seasonal"]  # type: ignore[index]
    model_label = str(selected["model"])
    bt = selected["metrics"]  # type: ignore[assignment]
    if model_label == "seasonal_naive":
        sm, fc = seasonal_naive_forecast(syn["price_rub"], horizon=7, season_len=7)
    else:
        sm, fc = naive_forecast(syn["price_rub"], horizon=7, alpha=0.35)
    st.session_state.last_forecast_mean = float(fc.mean()) if len(fc) else None
    st.session_state.last_hist_note = hist_note
    st.session_state.last_backtest = bt
    st.session_state.last_model_label = model_label
    n = len(syn)
    h = len(fc)
    chart_df = pd.DataFrame(
        {
            "История (RUB)": list(syn["price_rub"]) + [float("nan")] * h,
            "Сглаженный ряд": list(sm) + [float("nan")] * h,
            "Прогноз (7 дн.)": [float("nan")] * n + list(fc),
        }
    )
    st.line_chart(chart_df)
    lo, hi = forecast_interval(fc, float(bt.get("mae")) if bt.get("mae") is not None else None)
    band_df = pd.DataFrame(
        {
            "Нижняя граница прогноза": [float("nan")] * n + list(lo),
            "Верхняя граница прогноза": [float("nan")] * n + list(hi),
        }
    )
    st.area_chart(band_df)
    fc_mean = float(fc.mean())
    decision = recommendation_decision(
        last_price=last_rub,
        forecast_mean=fc_mean,
        model_mae=float(bt.get("mae")) if bt.get("mae") is not None else None,
        risk=risk,
    )
    st.markdown(recommendation_text(last_rub, fc_mean, bt.get("mae"), risk))
    st.caption(
        f"Дельта прогноза к текущей цене: **{decision['delta_pct']:.2f}%**, "
        f"порог: **{decision['threshold_pct']:.2f}%**, "
        f"уверенность решения: **{decision['confidence']:.2f}**."
    )
    cmp_df = pd.DataFrame(
        [
            {
                "Модель": "exp_smoothing_baseline",
                "MAE": bt_exp.get("mae"),
                "RMSE": bt_exp.get("rmse"),
                "MAPE, %": bt_exp.get("mape"),
            },
            {
                "Модель": "seasonal_naive",
                "MAE": bt_season.get("mae"),
                "RMSE": bt_season.get("rmse"),
                "MAPE, %": bt_season.get("mape"),
            },
        ]
    )
    st.caption(f"Выбрана модель для прогноза: **{model_label}** (по минимуму MAE на backtest).")
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)
    c_mae, c_rmse, c_mape, c_folds = st.columns(4)
    c_mae.metric("MAE", f"{bt.get('mae', float('nan')):.1f}")
    c_rmse.metric("RMSE", f"{bt.get('rmse', float('nan')):.1f}")
    c_mape.metric("MAPE, %", f"{bt.get('mape', float('nan')):.2f}")
    c_folds.metric("Фолды backtest", int(bt.get("n_folds", 0)))
    if origin_api and dest_api and int(bt.get("n_folds", 0)) > 0:
        run_sig = f"{origin_api}|{dest_api}|{len(syn)}|{float(bt['mae']):.4f}|{risk}|{model_label}"
        try:
            if st.session_state.get("last_saved_run_sig") != run_sig:
                database.save_model_run(
                    origin=origin_api,
                    destination=dest_api,
                    model_name=model_label,
                    history_points=len(syn),
                    horizon=7,
                    mae=float(bt["mae"]),
                    rmse=float(bt["rmse"]),
                    mape=float(bt["mape"]),
                    risk_profile=risk,
                )
                if origin_api and dest_api:
                    database.save_recommendation(
                        origin=origin_api,
                        destination=dest_api,
                        model_name=model_label,
                        risk_profile=risk,
                        last_price_rub=last_rub,
                        forecast_mean_rub=fc_mean,
                        decision=str(decision["action"]),
                        confidence=float(decision["confidence"]),
                        delta_pct=float(decision["delta_pct"]),
                        threshold_pct=float(decision["threshold_pct"]),
                    )
                st.session_state.last_saved_run_sig = run_sig
        except Exception:
            pass
    st.caption(
        f"Источник ряда: **{hist_note}**. Прогноз — baseline (экспоненциальное сглаживание) с rolling backtest. "
        f"Профиль риска: **{risk}**."
    )
else:
    st.write("Сначала выполните поиск билетов.")

st.markdown("**Журнал качества модели (последние запуски):**")
try:
    runs = database.load_latest_model_runs(limit=10)
except Exception:
    runs = pd.DataFrame()
if not runs.empty:
    st.dataframe(runs, use_container_width=True, hide_index=True)
else:
    st.caption("Пока нет запусков модели. Выполните поиск и откройте блок прогноза.")

st.markdown("**Лучшие модели по маршрутам (по среднему MAE):**")
try:
    best_routes = database.load_best_models_by_route(limit=15)
except Exception:
    best_routes = pd.DataFrame()
if not best_routes.empty:
    st.dataframe(best_routes, use_container_width=True, hide_index=True)
else:
    st.caption("Пока недостаточно запусков модели для рейтинга маршрутов.")

st.markdown("**Журнал рекомендаций (последние решения):**")
try:
    rec_log = database.load_recent_recommendations(limit=15)
except Exception:
    rec_log = pd.DataFrame()
if not rec_log.empty:
    st.dataframe(rec_log, use_container_width=True, hide_index=True)
else:
    st.caption("Пока нет сохраненных рекомендаций.")

st.markdown("**Эксперимент по горизонтам прогноза (baseline):**")
if st.session_state.get("last_offers"):
    horizons = [1, 3, 7]
    exp_rows: list[dict] = []
    if "syn" in locals():
        for hz in horizons:
            bt_h = rolling_backtest(
                syn["price_rub"], train_min=14, horizon=hz, alpha=0.35, model="exp_smoothing"
            )
            exp_rows.append(
                {
                    "Горизонт, дни": hz,
                    "Модель": "exp_smoothing_baseline",
                    "MAE": bt_h["mae"],
                    "RMSE": bt_h["rmse"],
                    "MAPE, %": bt_h["mape"],
                    "Фолды": bt_h["n_folds"],
                }
            )
            bt_h_s = rolling_backtest(
                syn["price_rub"], train_min=14, horizon=hz, model="seasonal_naive", season_len=7
            )
            exp_rows.append(
                {
                    "Горизонт, дни": hz,
                    "Модель": "seasonal_naive",
                    "MAE": bt_h_s["mae"],
                    "RMSE": bt_h_s["rmse"],
                    "MAPE, %": bt_h_s["mape"],
                    "Фолды": bt_h_s["n_folds"],
                }
            )
    exp_df = pd.DataFrame(exp_rows)
    if not exp_df.empty:
        st.dataframe(exp_df, use_container_width=True, hide_index=True)
        st.download_button(
            label="Скачать эксперимент (CSV)",
            data=exp_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="forecast_experiment.csv",
            mime="text/csv",
            key="dl_csv_experiment",
        )
    else:
        st.caption("Недостаточно данных для эксперимента.")
else:
    st.caption("Эксперимент доступен после выполнения поиска.")

st.divider()
st.subheader("Режим отчета (для пояснительной записки)")
st.caption(
    "Формирует краткую сводку результатов по текущей истории: метрики, корреляции, "
    "сезонность, качество baseline и рекомендации по развитию."
)

report_btn = st.button("Сформировать сводку для отчета", type="secondary")
if report_btn:
    if hist.empty:
        st.warning("История пуста. Сначала выполните несколько поисков для накопления данных.")
    else:
        clean_rub = clean_outliers_iqr(hist["price_rub"])
        m_rub = metrics_series(clean_rub)
        rows_total = int(len(hist))
        rows_clean = int(len(clean_rub))
        rows_dropped = max(0, rows_total - rows_clean)
        corr_btc = float("nan")
        vol_btc = float("nan")
        if "btc_rub" in hist.columns and len(hist) >= 3:
            corr_btc = correlation_pair(hist["price_rub"], hist["btc_rub"])
            vol_btc = volatility_daily_returns(hist["btc_rub"])

        quality_note = "Недостаточно данных по текущему маршруту для backtest."
        mae = rmse = mape = float("nan")
        if st.session_state.get("last_backtest"):
            bt = st.session_state.last_backtest
            mae = float(bt.get("mae", float("nan")))
            rmse = float(bt.get("rmse", float("nan")))
            mape = float(bt.get("mape", float("nan")))
            quality_note = (
                f"Baseline (exp smoothing): MAE={mae:.2f}, RMSE={rmse:.2f}, "
                f"MAPE={mape:.2f}% (walk-forward)."
            )

        season_text = seasonality_report(hist)
        best_text = best_purchase_window_report(hist)
        report_md = (
            "## Сводка результатов прототипа\n\n"
            f"- Наблюдений в истории: **{rows_total}**.\n"
            f"- После фильтрации выбросов (IQR): **{rows_clean}**, исключено: **{rows_dropped}**.\n"
            f"- Метрики лучшей цены (RUB): min **{m_rub['min']:.0f}**, max **{m_rub['max']:.0f}**, "
            f"mean **{m_rub['mean']:.0f}**, std **{m_rub['std']:.0f}**.\n"
            f"- Корреляция лучшей цены и BTC/RUB: **{corr_btc:.3f}**.\n"
            f"- Волатильность BTC/RUB (дневные изменения): **{vol_btc:.4f}**.\n"
            f"- Качество прогноза: {quality_note}\n\n"
            "### Сезонность\n"
            f"{season_text}\n\n"
            "### Эвристика лучшего окна покупки\n"
            f"{best_text}\n\n"
            "### Вывод\n"
            "Прототип реализует полный цикл: поиск билетов, пересчет в криптовалюты, "
            "накопление истории, анализ временных рядов, baseline-прогноз и формирование рекомендации.\n\n"
            "### Следующие шаги\n"
            "1. Расширить датасет (маршруты/периоды/частота запросов).\n"
            "2. Добавить сравнение нескольких моделей (seasonal naive, Prophet/ARIMA).\n"
            "3. Внедрить мониторинг drift и регулярную переоценку качества модели.\n"
        )
        st.markdown(report_md)

        report_tbl = pd.DataFrame(
            [
                {"Метрика": "observations_total", "Значение": rows_total},
                {"Метрика": "observations_after_outlier_filter", "Значение": rows_clean},
                {"Метрика": "outliers_removed", "Значение": rows_dropped},
                {"Метрика": "price_rub_min", "Значение": m_rub["min"]},
                {"Метрика": "price_rub_max", "Значение": m_rub["max"]},
                {"Метрика": "price_rub_mean", "Значение": m_rub["mean"]},
                {"Метрика": "price_rub_std", "Значение": m_rub["std"]},
                {"Метрика": "corr_price_btc_rub", "Значение": corr_btc},
                {"Метрика": "volatility_btc_returns", "Значение": vol_btc},
                {"Метрика": "baseline_mae", "Значение": mae},
                {"Метрика": "baseline_rmse", "Значение": rmse},
                {"Метрика": "baseline_mape_percent", "Значение": mape},
            ]
        )
        st.dataframe(report_tbl, use_container_width=True, hide_index=True)
        st.download_button(
            label="Скачать сводку (Markdown)",
            data=report_md.encode("utf-8"),
            file_name="diploma_report_summary.md",
            mime="text/markdown",
            key="dl_report_md",
        )
        st.download_button(
            label="Скачать метрики (CSV)",
            data=report_tbl.to_csv(index=False).encode("utf-8-sig"),
            file_name="diploma_report_metrics.csv",
            mime="text/csv",
            key="dl_report_csv",
        )

st.markdown("**Раздел 4. Экспериментальная часть (академический формат):**")
exp_section_btn = st.button("Сформировать раздел 4 для ВКР", type="secondary")
if exp_section_btn:
    if hist.empty:
        st.warning("История пуста. Невозможно сформировать экспериментальную часть без наблюдений.")
    else:
        clean_rub = clean_outliers_iqr(hist["price_rub"])
        m_rub = metrics_series(clean_rub)
        n_total = int(len(hist))
        n_clean = int(len(clean_rub))
        n_drop = max(0, n_total - n_clean)
        routes_n = int(hist[["origin", "destination"]].drop_duplicates().shape[0]) if {"origin", "destination"}.issubset(hist.columns) else 0
        period_from = str(hist["date"].iloc[0]) if "date" in hist.columns and n_total > 0 else "н/д"
        period_to = str(hist["date"].iloc[-1]) if "date" in hist.columns and n_total > 0 else "н/д"

        corr_btc = float("nan")
        vol_btc = float("nan")
        if "btc_rub" in hist.columns and len(hist) >= 3:
            corr_btc = correlation_pair(hist["price_rub"], hist["btc_rub"])
            vol_btc = volatility_daily_returns(hist["btc_rub"])

        bt_summary = "Оценка baseline не выполнена для текущего маршрута."
        bt_mae = bt_rmse = bt_mape = float("nan")
        if st.session_state.get("last_backtest"):
            bt = st.session_state.last_backtest
            bt_mae = float(bt.get("mae", float("nan")))
            bt_rmse = float(bt.get("rmse", float("nan")))
            bt_mape = float(bt.get("mape", float("nan")))
            bt_summary = (
                f"По результатам walk-forward backtesting получены: "
                f"MAE={bt_mae:.2f}, RMSE={bt_rmse:.2f}, MAPE={bt_mape:.2f}%."
            )

        h_rows = []
        if "syn" in locals():
            for hz in [1, 3, 7]:
                b = rolling_backtest(syn["price_rub"], train_min=14, horizon=hz, alpha=0.35)
                h_rows.append(
                    f"| {hz} | {b['mae']:.2f} | {b['rmse']:.2f} | {b['mape']:.2f} | {int(b['n_folds'])} |"
                )
        horizon_table = "\n".join(h_rows) if h_rows else "| - | - | - | - | - |"

        section4_md = (
            "## 4 Экспериментальная часть\n\n"
            "### 4.1 Цель и постановка эксперимента\n"
            "Цель эксперимента — оценить работоспособность прототипа системы анализа и прогнозирования стоимости авиабилетов "
            "с учетом криптовалютных котировок, а также получить количественные показатели точности базовой модели.\n\n"
            "### 4.2 Данные и подготовка\n"
            f"В эксперименте использованы данные локальной БД поисковых сессий. Период наблюдений: **{period_from} — {period_to}**. "
            f"Количество наблюдений: **{n_total}**, уникальных маршрутов: **{routes_n}**. "
            f"После очистки выбросов методом IQR осталось **{n_clean}** наблюдений, удалено **{n_drop}**.\n\n"
            "Используемые признаки и показатели:\n"
            "- минимальная цена билета по поисковой выдаче (RUB);\n"
            "- котировки BTC/RUB, ETH/RUB, USDT/RUB;\n"
            "- производные статистики: среднее, стандартное отклонение, корреляция, волатильность.\n\n"
            "### 4.3 Методика оценки\n"
            "Для прогнозирования использована baseline-модель экспоненциального сглаживания. "
            "Оценка качества выполнена методом walk-forward backtesting (скользящее окно обучения, прогноз на фиксированный горизонт).\n\n"
            "Метрики качества:\n"
            "- MAE (средняя абсолютная ошибка);\n"
            "- RMSE (квадратичная ошибка);\n"
            "- MAPE (средняя абсолютная процентная ошибка).\n\n"
            "### 4.4 Результаты эксперимента\n"
            f"Основные статистики цены (после очистки): min={m_rub['min']:.0f} RUB, max={m_rub['max']:.0f} RUB, "
            f"mean={m_rub['mean']:.0f} RUB, std={m_rub['std']:.0f} RUB.\n\n"
            f"Корреляция между лучшей ценой билета и BTC/RUB: **{corr_btc:.3f}**. "
            f"Волатильность дневных изменений BTC/RUB: **{vol_btc:.4f}**.\n\n"
            f"{bt_summary}\n\n"
            "Сравнение качества baseline по горизонтам прогноза:\n\n"
            "| Горизонт, дни | MAE | RMSE | MAPE, % | Фолды |\n"
            "|---:|---:|---:|---:|---:|\n"
            f"{horizon_table}\n\n"
            "### 4.5 Интерпретация результатов\n"
            "Полученные результаты подтверждают возможность использования разработанного прототипа для "
            "оперативного мониторинга цен и формирования базовых рекомендаций (купить/подождать/отслеживать). "
            "При увеличении горизонта прогноза ошибка ожидаемо возрастает, что соответствует свойствам временных рядов.\n\n"
            "### 4.6 Ограничения эксперимента\n"
            "- ограниченный объем исторических данных;\n"
            "- зависимость от внешних API и их полноты;\n"
            "- использование baseline-модели без расширенного учета календарных факторов и трендов спроса.\n\n"
            "### 4.7 Вывод по разделу\n"
            "Экспериментальная проверка показала, что система выполняет полный цикл обработки данных и предоставляет "
            "количественно оцениваемый прогноз. Разработанный прототип может рассматриваться как основа для "
            "дальнейшего улучшения точности за счет расширения датасета и применения более сложных моделей прогнозирования.\n"
        )
        st.markdown(section4_md)
        st.download_button(
            label="Скачать раздел 4 (Markdown)",
            data=section4_md.encode("utf-8"),
            file_name="section_4_experiment.md",
            mime="text/markdown",
            key="dl_section4_md",
        )

st.divider()
st.subheader("LLM-объяснение (GigaChat)")
st.caption(
    "Этот блок делает текстовое объяснение результатов анализа/прогноза. "
    "Для работы добавьте ключи GigaChat в `.env` (см. `.env.example`)."
)

col_llm_a, col_llm_b = st.columns([1, 2])
with col_llm_a:
    gen = st.button("Сгенерировать объяснение", type="primary")
with col_llm_b:
    st.write("")

if gen:
    # Сводка по анализу (по БД)
    hist_summary: dict = {"searches_n": 0}
    if isinstance(hist, pd.DataFrame) and not hist.empty:
        try:
            m = metrics_series(hist["price_rub"])
            hist_summary = {
                "searches_n": int(len(hist)),
                "price_rub_min_overall": m["min"],
                "price_rub_mean_overall": m["mean"],
                "price_rub_max_overall": m["max"],
                "price_rub_std_overall": m["std"],
                "last_results_n": int(hist.iloc[-1].get("results_n")) if "results_n" in hist.columns else None,
                "last_batch_mean": float(hist.iloc[-1].get("price_batch_mean")) if "price_batch_mean" in hist.columns else None,
            }
            if "btc_rub" in hist.columns and len(hist) >= 3:
                hist_summary["corr_price_btc_rub"] = correlation_pair(hist["price_rub"], hist["btc_rub"])
        except Exception:
            pass

    # Сводка прогноза (по текущему маршруту)
    forecast_summary: dict = {"note": "Нет активного маршрута — сначала выполните поиск билетов."}
    if st.session_state.get("last_offers"):
        try:
            last_rub = min(o.price_rub for o in st.session_state.last_offers)
            forecast_summary = {
                "route": f"{origin_api}->{dest_api}",
                "last_best_price_rub": float(last_rub),
                "risk_profile": risk,
                "forecast_mean_rub_7d": st.session_state.get("last_forecast_mean"),
                "history_source_note": st.session_state.get("last_hist_note"),
                "recommendation_rule": "exp_smoothing_vs_last_price",
            }
        except Exception:
            pass

    system, user = build_explanation_prompt(hist_summary=hist_summary, forecast_summary=forecast_summary)
    try:
        with st.spinner("Запрашиваю GigaChat…"):
            text = chat_complete(system=system, user=user, max_tokens=800, temperature=0.2)
        st.markdown(text)
    except Exception as e:
        st.error(f"LLM недоступен или не настроен: {e}")

st.divider()
st.caption(
    "Справочник подсказок: `api.travelpayouts.com/data/ru/cities.json` и `airports.json`. "
    "Ссылки ведут на страницу поиска Aviasales с выбранными датами."
)
