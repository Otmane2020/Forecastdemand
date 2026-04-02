import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from utils.ai_copilot import render_copilot_popup
from config import COLORS


def render(ts: pd.DataFrame, raw_df: pd.DataFrame, mapping: dict, metrics_summary: dict):
    st.markdown("""
    <div class="page-header">
        <h1>📊 Tableau de Bord Global</h1>
        <p>Vue d'ensemble des performances, tendances et alertes clés</p>
    </div>
    """, unsafe_allow_html=True)

    if ts is None or ts.empty:
        st.markdown('<div class="alert-warning">⚠️ Aucune donnée chargée. Importez un fichier dans <b>Connecteurs</b>.</div>', unsafe_allow_html=True)
        render_copilot_popup("dashboard", "Aucune donnée importée.")
        return

    vals = ts["y"].values
    n = len(vals)
    total_sales = vals.sum()
    avg_sales = vals.mean()
    last_period = vals[-1]
    prev_period = vals[-2] if n > 1 else last_period
    delta_pct = ((last_period - prev_period) / prev_period * 100) if prev_period != 0 else 0

    # ── KPI Row ──
    c1, c2, c3, c4, c5 = st.columns(5)
    _kpi(c1, "Total Ventes", f"{total_sales:,.0f}", f"📦 {n} périodes", "neutral")
    _kpi(c2, "Moyenne / Période", f"{avg_sales:,.1f}", "", "neutral")
    _kpi(c3, "Dernière Période", f"{last_period:,.1f}", f"{delta_pct:+.1f}% vs préc.", "positive" if delta_pct >= 0 else "negative")
    best_model = metrics_summary.get("best_model", "—")
    best_acc = metrics_summary.get("best_accuracy", 0)
    _kpi(c4, "Meilleur Modèle", best_model, f"Accuracy {best_acc:.1f}%", "positive")
    best_mape = metrics_summary.get("best_mape", 0)
    _kpi(c5, "MAPE", f"{best_mape:.1f}%", "Meilleur modèle", "positive" if best_mape < 15 else "warning")

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Main Chart ──
    col_main, col_dist = st.columns([2, 1])

    with col_main:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">📈 Historique des Ventes</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-subtitle">Tendance + Moyenne mobile 4 périodes</div>', unsafe_allow_html=True)
        fig = go.Figure()
        dates = ts.index
        ma4 = ts["y"].rolling(4).mean()
        fig.add_trace(go.Scatter(
            x=dates, y=vals, name="Ventes réelles",
            line=dict(color=COLORS["primary"], width=2),
            fill="tozeroy", fillcolor="rgba(0,102,255,0.08)"
        ))
        fig.add_trace(go.Scatter(
            x=dates, y=ma4, name="MA 4P",
            line=dict(color=COLORS["accent"], width=2, dash="dash")
        ))
        _style_fig(fig)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with col_dist:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">📊 Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-subtitle">Histogramme des ventes</div>', unsafe_allow_html=True)
        fig2 = go.Figure(go.Histogram(
            x=vals, nbinsx=20,
            marker_color=COLORS["primary"],
            opacity=0.8,
        ))
        _style_fig(fig2, height=250)
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    # ── By Category / Product ──
    col_cat, col_trend = st.columns(2)

    product_col = mapping.get("product")
    category_col = mapping.get("category")
    sales_col = mapping.get("sales")

    with col_cat:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">🏷️ Ventes par Produit/Catégorie</div>', unsafe_allow_html=True)
        if product_col and product_col in raw_df.columns and sales_col:
            grp = raw_df.groupby(product_col)[sales_col].sum().nlargest(10).reset_index()
            fig3 = go.Figure(go.Bar(
                x=grp[product_col], y=grp[sales_col],
                marker_color=COLORS["primary"],
                text=grp[sales_col].round(0),
                textposition="outside",
            ))
            _style_fig(fig3, height=280)
            st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown('<div class="alert-warning">Colonne Produit non détectée.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_trend:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">📅 Tendance YoY</div>', unsafe_allow_html=True)
        if len(ts) >= 26:
            half = len(ts) // 2
            prev_h = ts["y"].values[:half]
            curr_h = ts["y"].values[half:2*half]
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(y=prev_h, name="Période N-1", line=dict(color="#334466", width=2)))
            fig4.add_trace(go.Scatter(y=curr_h, name="Période N", line=dict(color=COLORS["primary"], width=2)))
            _style_fig(fig4, height=280)
            st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Données insuffisantes pour comparaison YoY (min 26 périodes).")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Alerts ──
    st.markdown("### 🔔 Alertes Intelligentes")
    alerts = _generate_alerts(ts, metrics_summary)
    for a in alerts:
        st.markdown(f'<div class="alert-{a["type"]}">{a["icon"]} {a["msg"]}</div>', unsafe_allow_html=True)

    # ── Copilot ──
    context = f"Données: {n} périodes. Total ventes: {total_sales:.0f}. Moyenne: {avg_sales:.1f}. Meilleur modèle: {best_model} (MAPE: {best_mape:.1f}%)."
    render_copilot_popup("dashboard", context)


def _kpi(col, label, value, delta, delta_type):
    delta_color = {"positive": "#00D4AA", "negative": "#FF4757", "warning": "#FFB347", "neutral": "#7B9EC8"}[delta_type]
    col.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-delta" style="color:{delta_color}">{delta}</div>
    </div>
    """, unsafe_allow_html=True)


def _style_fig(fig: go.Figure, height: int = 300):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#7B9EC8", size=11),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#7B9EC8", size=10),
            orientation="h", yanchor="bottom", y=1.02
        ),
        xaxis=dict(gridcolor="rgba(0,102,255,0.1)", zerolinecolor="rgba(0,102,255,0.1)"),
        yaxis=dict(gridcolor="rgba(0,102,255,0.1)", zerolinecolor="rgba(0,102,255,0.1)"),
    )


def _generate_alerts(ts: pd.DataFrame, metrics: dict) -> list:
    alerts = []
    vals = ts["y"].values
    if len(vals) >= 4:
        last4 = vals[-4:]
        if last4[-1] < last4.mean() * 0.8:
            alerts.append({"type": "danger", "icon": "🔻", "msg": f"Baisse significative : dernière période {vals[-1]:.0f} vs moy. 4P {last4.mean():.0f}"})
        if last4[-1] > last4.mean() * 1.3:
            alerts.append({"type": "success", "icon": "📈", "msg": f"Hausse exceptionnelle : +{((vals[-1]/last4.mean()-1)*100):.0f}% vs moy. 4P"})
    mape = metrics.get("best_mape", 0)
    if mape > 25:
        alerts.append({"type": "warning", "icon": "⚠️", "msg": f"MAPE élevé ({mape:.1f}%) — précision à améliorer. Vérifiez les outliers ou enrichissez les données."})
    elif mape < 10:
        alerts.append({"type": "success", "icon": "✅", "msg": f"Excellente précision : MAPE {mape:.1f}%"})
    if not alerts:
        alerts.append({"type": "success", "icon": "✅", "msg": "Aucune anomalie détectée. Données stables."})
    return alerts
