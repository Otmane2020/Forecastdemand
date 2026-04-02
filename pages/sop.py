import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.ai_copilot import render_copilot_popup
from config import COLORS


def render(ts: pd.DataFrame, raw_df: pd.DataFrame, mapping: dict):
    st.markdown("""
    <div class="page-header">
        <h1>🔄 S&OP — Sales & Operations Planning</h1>
        <p>Réconciliation demande / capacité · Scénarios · Plan consensuel</p>
    </div>
    """, unsafe_allow_html=True)

    if ts is None or ts.empty:
        st.markdown('<div class="alert-warning">⚠️ Aucune donnée chargée.</div>', unsafe_allow_html=True)
        render_copilot_popup("sop")
        return

    vals = ts["y"].values
    n = len(vals)

    # ── Tabs S&OP ──
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Plan de Demande", "🏭 Capacité", "🔀 Scénarios", "📊 Réconciliation"])

    with tab1:
        _render_demand_plan(ts)

    with tab2:
        _render_capacity(ts)

    with tab3:
        _render_scenarios(ts)

    with tab4:
        _render_reconciliation(ts)

    context = f"Données S&OP: {n} périodes, avg={vals.mean():.1f}, dernier={vals[-1]:.1f}"
    render_copilot_popup("sop", context)


def _render_demand_plan(ts: pd.DataFrame):
    st.markdown("### 📋 Plan de Demande — Horizon Roulant 13 Semaines")
    vals = ts["y"].values
    n = len(vals)
    last_date = ts.index[-1]
    freq = ts.index.freq or "W"
    future_dates = pd.date_range(last_date, periods=14, freq=freq)[1:]

    # Simulate forecast vs consensus
    np.random.seed(42)
    stat_fcst = vals[-1] * (1 + np.random.normal(0, 0.05, 13))
    commercial_fcst = stat_fcst * np.random.uniform(0.9, 1.15, 13)
    consensus = (stat_fcst * 0.6 + commercial_fcst * 0.4)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts.index[-26:], y=vals[-26:],
        name="Réalisé", line=dict(color="#334466", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=future_dates, y=stat_fcst,
        name="Prév. Statistique", line=dict(color=COLORS["primary"], width=2, dash="dash")
    ))
    fig.add_trace(go.Scatter(
        x=future_dates, y=commercial_fcst,
        name="Prév. Commercial", line=dict(color=COLORS["warning"], width=2, dash="dot")
    ))
    fig.add_trace(go.Scatter(
        x=future_dates, y=consensus,
        name="Consensus", line=dict(color=COLORS["success"], width=3)
    ))
    fig.add_vline(x=str(last_date), line_dash="dash", line_color="rgba(255,255,255,0.2)")
    _style_fig(fig, 380)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Plan table
    plan_df = pd.DataFrame({
        "Semaine": future_dates.strftime("%Y-%m-%d"),
        "Prév. Stat.": stat_fcst.round(0),
        "Prév. Commercial": commercial_fcst.round(0),
        "Consensus": consensus.round(0),
        "Écart Stat/Comm": (commercial_fcst - stat_fcst).round(0),
        "Écart %": ((commercial_fcst - stat_fcst) / (stat_fcst + 1e-9) * 100).round(1),
    })
    st.dataframe(plan_df, use_container_width=True, hide_index=True)


def _render_capacity(ts: pd.DataFrame):
    st.markdown("### 🏭 Plan de Capacité & Ressources")

    col1, col2, col3 = st.columns(3)
    with col1:
        capacity = st.number_input("Capacité Max / Période", value=200.0, step=10.0)
    with col2:
        current_load = ts["y"].values[-4:].mean()
        st.metric("Charge Actuelle (moy. 4P)", f"{current_load:.0f}", f"{current_load/capacity*100:.0f}% capacité")
    with col3:
        slack = capacity - current_load
        st.metric("Marge Disponible", f"{slack:.0f}", f"{'✅ OK' if slack > 0 else '⚠️ Surchargé'}")

    vals = ts["y"].values[-13:] if len(ts) >= 13 else ts["y"].values
    weeks = [f"S-{13-i}" for i in range(len(vals))]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=weeks, y=vals,
        name="Demande",
        marker_color=[COLORS["danger"] if v > capacity else COLORS["primary"] for v in vals],
    ))
    fig.add_hline(y=capacity, line_color=COLORS["success"], line_dash="dash",
                  annotation_text=f"Capacité {capacity:.0f}", annotation_position="right")
    _style_fig(fig, 300)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Utilization gauge
    utilization = current_load / capacity * 100
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=utilization,
        title={"text": "Taux d'Utilisation (%)", "font": {"color": "white", "size": 14}},
        gauge={
            "axis": {"range": [0, 120], "tickcolor": "#7B9EC8"},
            "bar": {"color": COLORS["primary"]},
            "steps": [
                {"range": [0, 70], "color": "rgba(0,212,170,0.15)"},
                {"range": [70, 90], "color": "rgba(255,179,71,0.15)"},
                {"range": [90, 120], "color": "rgba(255,71,87,0.15)"},
            ],
            "threshold": {"value": 100, "line": {"color": COLORS["danger"], "width": 2}},
        },
        number={"suffix": "%", "font": {"color": "white"}},
        delta={"reference": 85, "suffix": "% (cible)"},
    ))
    fig_gauge.update_layout(
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#7B9EC8"),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})


def _render_scenarios(ts: pd.DataFrame):
    st.markdown("### 🔀 Simulation de Scénarios")

    col1, col2, col3 = st.columns(3)
    with col1:
        growth_optimistic = st.slider("Scénario Optimiste (+%)", 0, 50, 20)
    with col2:
        growth_base = st.slider("Scénario Base (+%)", -20, 30, 5)
    with col3:
        growth_pessimistic = st.slider("Scénario Pessimiste (%)", -50, 0, -10)

    horizon = 13
    last_val = ts["y"].values[-1]
    last_date = ts.index[-1]
    freq = ts.index.freq or "W"
    future_dates = pd.date_range(last_date, periods=horizon + 1, freq=freq)[1:]

    base_trend = np.linspace(last_val, last_val * (1 + growth_base / 100), horizon)
    opt_trend = np.linspace(last_val, last_val * (1 + growth_optimistic / 100), horizon)
    pess_trend = np.linspace(last_val, last_val * (1 + growth_pessimistic / 100), horizon)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.index[-26:], y=ts["y"].values[-26:], name="Historique", line=dict(color="#334466", width=2)))
    fig.add_trace(go.Scatter(x=future_dates, y=opt_trend, name=f"Optimiste (+{growth_optimistic}%)", line=dict(color=COLORS["success"], width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=future_dates, y=base_trend, name=f"Base (+{growth_base}%)", line=dict(color=COLORS["primary"], width=2.5)))
    fig.add_trace(go.Scatter(x=future_dates, y=pess_trend, name=f"Pessimiste ({growth_pessimistic}%)", line=dict(color=COLORS["danger"], width=2, dash="dash")))
    # Fan between optimistic and pessimistic
    fig.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates)[::-1],
        y=list(opt_trend) + list(pess_trend)[::-1],
        fill="toself", fillcolor="rgba(0,102,255,0.06)",
        line=dict(color="rgba(0,0,0,0)"), name="Plage de scénarios"
    ))
    _style_fig(fig, 380)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Summary table
    st.markdown("#### Impact Quantifié")
    c1, c2, c3 = st.columns(3)
    c1.metric("Scénario Optimiste", f"{opt_trend.sum():,.0f}", f"+{(opt_trend.sum()/base_trend.sum()-1)*100:.0f}% vs Base")
    c2.metric("Scénario Base", f"{base_trend.sum():,.0f}", "Référence")
    c3.metric("Scénario Pessimiste", f"{pess_trend.sum():,.0f}", f"{(pess_trend.sum()/base_trend.sum()-1)*100:.0f}% vs Base")


def _render_reconciliation(ts: pd.DataFrame):
    st.markdown("### 📊 Réconciliation Plan vs Réel")

    n = min(13, len(ts))
    actual = ts["y"].values[-n:]
    np.random.seed(99)
    planned = actual * np.random.uniform(0.85, 1.15, n)
    dates = ts.index[-n:]

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.7, 0.3],
        shared_xaxes=True,
        vertical_spacing=0.05,
    )
    fig.add_trace(go.Bar(x=dates, y=planned, name="Plan", marker_color="rgba(0,102,255,0.5)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=actual, name="Réel", line=dict(color=COLORS["success"], width=2.5)), row=1, col=1)
    gap = actual - planned
    fig.add_trace(go.Bar(
        x=dates, y=gap,
        name="Écart",
        marker_color=[COLORS["success"] if v >= 0 else COLORS["danger"] for v in gap],
    ), row=2, col=1)
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.2)", row=2, col=1)

    fig.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#7B9EC8", size=11),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10), orientation="h", yanchor="bottom", y=1.02),
        xaxis=dict(gridcolor="rgba(0,102,255,0.1)"),
        yaxis=dict(gridcolor="rgba(0,102,255,0.1)"),
        xaxis2=dict(gridcolor="rgba(0,102,255,0.1)"),
        yaxis2=dict(gridcolor="rgba(0,102,255,0.1)"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # KPIs réconciliation
    otif = min(100, max(0, 100 - abs(gap).mean() / (actual.mean() + 1e-9) * 100))
    c1, c2, c3 = st.columns(3)
    c1.metric("Écart Plan/Réel Moyen", f"{gap.mean():+.1f}", f"{gap.mean()/(actual.mean()+1e-9)*100:+.1f}%")
    c2.metric("OTIF (approx.)", f"{otif:.1f}%", "On Time In Full")
    c3.metric("Fill Rate", f"{min(100, actual.sum()/planned.sum()*100):.1f}%", "vs Plan")


def _style_fig(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#7B9EC8", size=11),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10), orientation="h", yanchor="bottom", y=1.02),
        xaxis=dict(gridcolor="rgba(0,102,255,0.1)"),
        yaxis=dict(gridcolor="rgba(0,102,255,0.1)"),
    )
