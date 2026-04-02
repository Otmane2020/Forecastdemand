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
        <h1>💰 Finance — Prévision du Chiffre d'Affaires</h1>
        <p>Prévision CA · Marge · Budget vs Réel · Analyse financière</p>
    </div>
    """, unsafe_allow_html=True)

    if ts is None or ts.empty:
        st.markdown('<div class="alert-warning">⚠️ Aucune donnée chargée.</div>', unsafe_allow_html=True)
        render_copilot_popup("finance")
        return

    vals = ts["y"].values

    # ── Config Prix ──
    st.markdown("### ⚙️ Paramètres Financiers")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        prix_moyen = st.number_input("Prix Unitaire Moyen (€)", value=45.0, step=1.0)
    with col2:
        marge_pct = st.number_input("Marge Brute (%)", value=38.0, step=1.0)
    with col3:
        budget_growth = st.number_input("Croissance Budget (%)", value=8.0, step=1.0)
    with col4:
        horizon = st.selectbox("Horizon CA", [4, 8, 13, 26, 52], index=2)

    ca_hist = vals * prix_moyen
    marge_hist = ca_hist * marge_pct / 100

    # ── KPI Financiers ──
    total_ca = ca_hist.sum()
    total_marge = marge_hist.sum()
    ca_moy = ca_hist.mean()
    ca_last = ca_hist[-1]
    ca_prev = ca_hist[-2] if len(ca_hist) > 1 else ca_last
    delta = (ca_last - ca_prev) / ca_prev * 100 if ca_prev != 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    _kpi(c1, "CA Total Historique", f"{total_ca:,.0f} €", f"💰 {len(ca_hist)} périodes", "#00D4AA")
    _kpi(c2, "Marge Brute Totale", f"{total_marge:,.0f} €", f"{marge_pct:.0f}% du CA", "#0066FF")
    _kpi(c3, "CA Dernier Période", f"{ca_last:,.0f} €", f"{delta:+.1f}% vs préc.", "#00AAFF" if delta >= 0 else "#FF4757")
    _kpi(c4, "CA Moyen / Période", f"{ca_moy:,.0f} €", "Moyenne historique", "#7B9EC8")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # ── CA Forecast ──
    from models.forecasting import run_model
    best_model = st.session_state.get("forecast_model", "tes")
    qty_fcst = run_model(best_model, ts["y"], horizon)
    ca_fcst = qty_fcst * prix_moyen
    marge_fcst = ca_fcst * marge_pct / 100

    last_date = ts.index[-1]
    freq = ts.index.freq or "W"
    fcst_dates = pd.date_range(last_date, periods=horizon + 1, freq=freq)[1:]

    # Budget
    ca_budget = np.array([ca_hist.mean() * (1 + budget_growth / 100)] * horizon)

    # ── Main Chart CA ──
    col_main, col_pie = st.columns([2, 1])

    with col_main:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        fig = make_subplots(rows=2, cols=1, row_heights=[0.65, 0.35], shared_xaxes=True, vertical_spacing=0.05)
        # CA Historique
        fig.add_trace(go.Scatter(
            x=ts.index[-26:], y=ca_hist[-26:],
            name="CA Réalisé", line=dict(color="#334466", width=2),
            fill="tozeroy", fillcolor="rgba(0,40,80,0.4)"
        ), row=1, col=1)
        # CA Forecast
        fig.add_trace(go.Scatter(
            x=fcst_dates, y=ca_fcst,
            name="CA Prévu", line=dict(color=COLORS["primary"], width=2.5),
        ), row=1, col=1)
        # Budget
        fig.add_trace(go.Scatter(
            x=fcst_dates, y=ca_budget,
            name="Budget", line=dict(color=COLORS["warning"], width=1.5, dash="dot"),
        ), row=1, col=1)
        # Marge
        fig.add_trace(go.Bar(
            x=fcst_dates, y=marge_fcst,
            name="Marge Prévisionnelle",
            marker_color="rgba(0,212,170,0.5)",
        ), row=2, col=1)
        fig.add_vline(x=str(last_date), line_dash="dash", line_color="rgba(255,255,255,0.15)")
        fig.update_layout(
            height=420,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#7B9EC8", size=11),
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10), orientation="h", yanchor="bottom", y=1.02),
            xaxis=dict(gridcolor="rgba(0,102,255,0.1)"),
            yaxis=dict(gridcolor="rgba(0,102,255,0.1)", ticksuffix="€"),
            yaxis2=dict(gridcolor="rgba(0,102,255,0.1)", ticksuffix="€"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with col_pie:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">🍩 Décomposition CA Prévu</div>', unsafe_allow_html=True)
        total_fcst_ca = ca_fcst.sum()
        total_fcst_marge = marge_fcst.sum()
        total_cogs = total_fcst_ca - total_fcst_marge
        fig2 = go.Figure(go.Pie(
            labels=["Marge Brute", "Coût des Ventes"],
            values=[total_fcst_marge, total_cogs],
            hole=0.6,
            marker_colors=[COLORS["success"], "#1a3055"],
            textinfo="label+percent",
            insidetextfont=dict(color="white"),
        ))
        fig2.add_annotation(
            text=f"CA Total<br><b>{total_fcst_ca:,.0f}€</b>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(color="white", size=12),
        )
        fig2.update_layout(
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#7B9EC8", size=11),
            margin=dict(l=0, r=0, t=10, b=0),
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

        # Summary
        st.markdown(f"""
        <div style="padding:8px 0">
            <div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid rgba(0,102,255,0.1)">
                <span style="font-size:12px;color:#7B9EC8">CA Prévu Total</span>
                <span style="font-size:13px;color:white;font-weight:700">{total_fcst_ca:,.0f} €</span>
            </div>
            <div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid rgba(0,102,255,0.1)">
                <span style="font-size:12px;color:#7B9EC8">Marge Brute</span>
                <span style="font-size:13px;color:#00D4AA;font-weight:700">{total_fcst_marge:,.0f} €</span>
            </div>
            <div style="display:flex;justify-content:space-between;padding:6px 0">
                <span style="font-size:12px;color:#7B9EC8">vs Budget</span>
                <span style="font-size:13px;color:{'#00D4AA' if total_fcst_ca >= ca_budget.sum() else '#FF4757'};font-weight:700">
                    {(total_fcst_ca/ca_budget.sum()-1)*100:+.1f}%
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Waterfall Chart ──
    st.markdown("### 📊 Analyse Budget vs Prévision")
    col_w, col_table = st.columns([3, 2])
    with col_w:
        _render_waterfall(ca_hist, ca_fcst, ca_budget)
    with col_table:
        _render_financial_table(fcst_dates, ca_fcst, ca_budget, marge_fcst)

    context = f"CA prévu {horizon}P: {ca_fcst.sum():,.0f}€ · Marge: {marge_pct:.0f}% · vs Budget: {(ca_fcst.sum()/ca_budget.sum()-1)*100:+.1f}%"
    render_copilot_popup("finance", context)


def _kpi(col, label, value, subtitle, color):
    col.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="font-size:22px;color:{color}">{value}</div>
        <div style="font-size:11px;color:#4a6080;margin-top:4px">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def _render_waterfall(ca_hist, ca_fcst, ca_budget):
    ca_hist_total = ca_hist[-13:].sum() if len(ca_hist) >= 13 else ca_hist.sum()
    ca_fcst_total = ca_fcst.sum()
    ca_budget_total = ca_budget.sum()
    gap = ca_fcst_total - ca_budget_total

    fig = go.Figure(go.Waterfall(
        name="",
        orientation="v",
        measure=["absolute", "relative", "total", "relative", "total"],
        x=["CA Hist. (13P)", "Variation", "Prévision", "Écart Budget", "Budget"],
        y=[ca_hist_total, ca_fcst_total - ca_hist_total, 0, gap, 0],
        text=[f"{ca_hist_total:,.0f}€", f"{ca_fcst_total-ca_hist_total:+,.0f}€", f"{ca_fcst_total:,.0f}€", f"{gap:+,.0f}€", f"{ca_budget_total:,.0f}€"],
        textposition="outside",
        increasing=dict(marker=dict(color=COLORS["success"])),
        decreasing=dict(marker=dict(color=COLORS["danger"])),
        totals=dict(marker=dict(color=COLORS["primary"])),
        connector=dict(line=dict(color="rgba(0,102,255,0.3)", dash="dot")),
    ))
    fig.update_layout(
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#7B9EC8", size=11),
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(gridcolor="rgba(0,102,255,0.1)"),
        yaxis=dict(gridcolor="rgba(0,102,255,0.1)", ticksuffix="€"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_financial_table(dates, ca_fcst, ca_budget, marge_fcst):
    df = pd.DataFrame({
        "Période": dates.strftime("%Y-%m-%d"),
        "CA Prévu (€)": ca_fcst.round(0),
        "Budget (€)": ca_budget.round(0),
        "Écart (€)": (ca_fcst - ca_budget).round(0),
        "Écart %": ((ca_fcst / ca_budget - 1) * 100).round(1),
        "Marge (€)": marge_fcst.round(0),
    })
    st.dataframe(df, use_container_width=True, hide_index=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Export CA CSV", csv, "prevision_ca.csv", "text/csv")
