import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from models.forecasting import MODEL_REGISTRY, run_model, backtesting, auto_select_best_model
from utils.metrics import compute_all_metrics, rank_models
from utils.ai_copilot import render_copilot_popup
from config import COLORS, MODEL_NAMES, FORECAST_HORIZONS


def render(ts: pd.DataFrame, raw_df: pd.DataFrame, mapping: dict):
    st.markdown("""
    <div class="page-header">
        <h1>🔮 Prévision des Ventes</h1>
        <p>13 modèles · Backtesting walk-forward · Sélection automatique du meilleur modèle</p>
    </div>
    """, unsafe_allow_html=True)

    if ts is None or ts.empty:
        st.markdown('<div class="alert-warning">⚠️ Aucune donnée chargée.</div>', unsafe_allow_html=True)
        render_copilot_popup("forecast")
        return

    # ── Config Panel ──
    with st.container():
        col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns([2, 2, 1, 1])
        with col_cfg1:
            horizon = st.selectbox("Horizon de prévision (périodes)", FORECAST_HORIZONS, index=2)
        with col_cfg2:
            model_choice = st.selectbox(
                "Modèle",
                ["🤖 Auto (Meilleur modèle)"] + [f"{MODEL_NAMES[k]} ({k})" for k in MODEL_REGISTRY.keys()],
                index=0
            )
        with col_cfg3:
            n_splits = st.number_input("Backtests", min_value=2, max_value=10, value=5)
        with col_cfg4:
            show_ci = st.checkbox("Intervalles de confiance", value=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    run_btn = st.button("▶  Lancer la Prévision", use_container_width=False)

    if run_btn or st.session_state.get("forecast_done"):
        with st.spinner("Calcul en cours..."):
            if model_choice.startswith("🤖"):
                best_key, all_metrics = auto_select_best_model(ts["y"], horizon, n_splits=3)
                st.session_state["auto_selected"] = best_key
                st.session_state["all_metrics"] = all_metrics
            else:
                best_key = model_choice.split("(")[-1].rstrip(")")
                actual_bt, pred_bt = backtesting(ts["y"], best_key, n_splits=n_splits, horizon=horizon)
                all_metrics = {best_key: compute_all_metrics(actual_bt, pred_bt)} if len(actual_bt) > 0 else {}
                st.session_state["all_metrics"] = all_metrics

            forecast_vals = run_model(best_key, ts["y"], horizon)
            st.session_state["forecast_done"] = True
            st.session_state["forecast_vals"] = forecast_vals
            st.session_state["forecast_model"] = best_key
            st.session_state["forecast_horizon"] = horizon

    if not st.session_state.get("forecast_done"):
        _render_placeholder(ts)
        render_copilot_popup("forecast", "En attente de lancement de prévision.")
        return

    forecast_vals = st.session_state.get("forecast_vals", [])
    best_key = st.session_state.get("forecast_model", "")
    all_metrics = st.session_state.get("all_metrics", {})
    horizon = st.session_state.get("forecast_horizon", 13)

    # ── Best Model Badge ──
    label = MODEL_NAMES.get(best_key, best_key)
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:12px;margin:8px 0 20px 0">
        <span class="model-best">🏆 {label}</span>
        <span style="color:#7B9EC8;font-size:13px">Modèle sélectionné · {horizon} périodes de prévision</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Main Forecast Chart ──
    col_chart, col_metrics = st.columns([2, 1])

    with col_chart:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="chart-title">📈 Prévision · {label}</div>', unsafe_allow_html=True)

        hist_dates = ts.index
        hist_vals = ts["y"].values
        last_date = hist_dates[-1]
        freq = ts.index.freq or "W"
        forecast_dates = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]

        fig = go.Figure()
        # Historical
        fig.add_trace(go.Scatter(
            x=hist_dates, y=hist_vals,
            name="Historique", mode="lines",
            line=dict(color="#334466", width=2),
        ))
        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_dates, y=forecast_vals,
            name=f"Prévision ({label})", mode="lines+markers",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(size=6, color=COLORS["primary"]),
        ))
        # Confidence interval
        if show_ci:
            std = np.std(hist_vals[-26:]) if len(hist_vals) >= 26 else np.std(hist_vals)
            upper = forecast_vals + 1.645 * std
            lower = np.maximum(0, forecast_vals - 1.645 * std)
            fig.add_trace(go.Scatter(
                x=list(forecast_dates) + list(forecast_dates)[::-1],
                y=list(upper) + list(lower)[::-1],
                fill="toself", fillcolor="rgba(0,102,255,0.08)",
                line=dict(color="rgba(0,0,0,0)"),
                name="IC 90%",
            ))
        # Vertical separator
        fig.add_vline(x=str(last_date), line_dash="dash", line_color="rgba(0,102,255,0.4)")
        _style_fig(fig, 380)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with col_metrics:
        m = all_metrics.get(best_key, {})
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">📏 Métriques Backtesting</div>', unsafe_allow_html=True)
        _render_metric_pills(m)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Model Comparison ──
    if len(all_metrics) > 1:
        st.markdown("### 🏁 Classement des Modèles (Backtesting)")
        ranking = rank_models(all_metrics)
        ranking_disp = ranking.copy()
        ranking_disp["model"] = ranking_disp["model"].apply(lambda x: MODEL_NAMES.get(x, x))
        ranking_disp["rank"] = ranking_disp["rank"].apply(lambda r: "🥇" if r == 1 else ("🥈" if r == 2 else ("🥉" if r == 3 else str(r))))
        cols_show = ["rank", "model", "accuracy", "mape", "wmape", "rmse", "bias_pct", "r2"]
        cols_show = [c for c in cols_show if c in ranking_disp.columns]
        st.dataframe(
            ranking_disp[cols_show].set_index("rank"),
            use_container_width=True,
        )

        # Bar chart comparison
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">📊 Comparaison WMAPE par Modèle</div>', unsafe_allow_html=True)
        fig_cmp = go.Figure(go.Bar(
            x=ranking["model"].apply(lambda x: MODEL_NAMES.get(x, x)),
            y=ranking["wmape"],
            marker_color=[COLORS["primary"] if i == 0 else "#1a3055" for i in range(len(ranking))],
            text=ranking["wmape"].round(1),
            textposition="outside",
        ))
        _style_fig(fig_cmp, 280)
        st.plotly_chart(fig_cmp, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Forecast Table ──
    st.markdown("### 📋 Tableau des Prévisions")
    freq_label = "Semaine"
    fdf = pd.DataFrame({
        "Période": [f"{freq_label} {i+1}" for i in range(len(forecast_vals))],
        "Date": forecast_dates[:len(forecast_vals)].strftime("%Y-%m-%d"),
        "Prévision": forecast_vals.round(1),
    })
    if show_ci:
        std = np.std(ts["y"].values[-26:])
        fdf["Borne Inf (90%)"] = np.maximum(0, forecast_vals - 1.645 * std).round(1)
        fdf["Borne Sup (90%)"] = (forecast_vals + 1.645 * std).round(1)
    st.dataframe(fdf, use_container_width=True, hide_index=True)

    # Téléchargement
    csv = fdf.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Exporter CSV", csv, "previsions.csv", "text/csv")

    context = f"Modèle: {label}. MAPE: {m.get('mape',0):.1f}%. Accuracy: {m.get('accuracy',0):.1f}%. Horizon: {horizon} périodes."
    render_copilot_popup("forecast", context)


def _render_metric_pills(m: dict):
    metrics_display = [
        ("MAPE", f"{m.get('mape', 0):.1f}%", m.get("mape", 50), 10, 25),
        ("WMAPE", f"{m.get('wmape', 0):.1f}%", m.get("wmape", 50), 10, 25),
        ("Accuracy", f"{m.get('accuracy', 0):.1f}%", 100 - m.get("accuracy", 0), 10, 25),
        ("RMSE", f"{m.get('rmse', 0):.1f}", None, None, None),
        ("Bias", f"{m.get('bias_pct', 0):+.1f}%", abs(m.get("bias_pct", 0)), 5, 15),
        ("R²", f"{m.get('r2', 0):.3f}", None, None, None),
        ("sMAPE", f"{m.get('smape', 0):.1f}%", m.get("smape", 50), 10, 25),
        ("Tracking Signal", f"{m.get('tracking_signal', 0):.2f}", None, None, None),
    ]
    for name, val, score, good, bad in metrics_display:
        if score is not None:
            if score <= good:
                color, dot = "#00D4AA", "🟢"
            elif score <= bad:
                color, dot = "#FFB347", "🟡"
            else:
                color, dot = "#FF4757", "🔴"
        else:
            color, dot = "#7B9EC8", "⚪"
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
                    padding:8px 12px;border-bottom:1px solid rgba(0,102,255,0.1)">
            <span style="font-size:12px;color:#7B9EC8">{dot} {name}</span>
            <span style="font-size:14px;font-weight:700;color:{color}">{val}</span>
        </div>
        """, unsafe_allow_html=True)


def _render_placeholder(ts: pd.DataFrame):
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts.index, y=ts["y"].values,
        line=dict(color="#334466", width=2),
        name="Historique"
    ))
    _style_fig(fig, 350)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)


def _style_fig(fig: go.Figure, height: int = 350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#7B9EC8", size=11),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7B9EC8", size=10), orientation="h", yanchor="bottom", y=1.02),
        xaxis=dict(gridcolor="rgba(0,102,255,0.1)", zerolinecolor="rgba(0,102,255,0.1)"),
        yaxis=dict(gridcolor="rgba(0,102,255,0.1)", zerolinecolor="rgba(0,102,255,0.1)"),
    )
