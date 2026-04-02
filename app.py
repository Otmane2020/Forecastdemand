"""
ForecastIQ Pro — Application de Prévision des Ventes
Blue Luxury SaaS · 13 Modèles · Copilot IA · Multi-onglets
"""

import streamlit as st
import pandas as pd
import os

# ── Page Config (MUST be first) ──
st.set_page_config(
    page_title="ForecastIQ Pro",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "ForecastIQ Pro — Prévision des ventes intelligente"},
)

# ── Load CSS ──
css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Session State Init ──
if "ts" not in st.session_state:
    st.session_state["ts"] = None
if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = None
if "mapping" not in st.session_state:
    st.session_state["mapping"] = {}
if "forecast_done" not in st.session_state:
    st.session_state["forecast_done"] = False
if "forecast_vals" not in st.session_state:
    st.session_state["forecast_vals"] = None
if "forecast_model" not in st.session_state:
    st.session_state["forecast_model"] = ""
if "all_metrics" not in st.session_state:
    st.session_state["all_metrics"] = {}
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dashboard"

# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <h1>🔮 ForecastIQ Pro</h1>
        <p>Prévision Intelligente des Ventes v2.0</p>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    nav_items = [
        ("Dashboard", "📊", "Vue d'ensemble"),
        ("Prévision", "🔮", "13 modèles · Auto-sélection"),
        ("KPI & Rapports", "📏", "Métriques · Accuracy"),
        ("S&OP", "🔄", "Demande · Capacité"),
        ("Finance", "💰", "CA · Marge · Budget"),
        ("Connecteurs", "🔌", "CSV · Excel · ERP"),
        ("Stock & Inventaire", "📦", "Couverture · EOQ"),
    ]

    for page, icon, desc in nav_items:
        is_active = st.session_state["active_page"] == page
        bg = "rgba(0,102,255,0.20)" if is_active else "transparent"
        border = "1px solid #0066FF" if is_active else "1px solid transparent"
        color = "#5599FF" if is_active else "#7B9EC8"

        if st.button(
            f"{icon}  {page}",
            key=f"nav_{page}",
            use_container_width=True,
            help=desc,
        ):
            st.session_state["active_page"] = page
            st.rerun()

        st.markdown(f"""
        <style>
        div[data-testid="stButton"]:has(button[kind="secondary"][key="nav_{page}"]) button {{
            background: {bg} !important;
            border: {border} !important;
            color: {color} !important;
            text-align: left !important;
            border-radius: 10px !important;
            padding: 10px 14px !important;
            font-size: 13px !important;
            box-shadow: none !important;
            font-weight: {'600' if is_active else '400'} !important;
        }}
        </style>
        """, unsafe_allow_html=True)

    # Data status
    st.markdown("<hr>", unsafe_allow_html=True)
    ts = st.session_state.get("ts")
    raw_df = st.session_state.get("raw_df")

    if ts is not None and not ts.empty:
        n = len(ts)
        st.markdown(f"""
        <div style="background:rgba(0,212,170,0.08);border:1px solid rgba(0,212,170,0.2);
                    border-radius:10px;padding:12px;font-size:12px">
            <div style="color:#00D4AA;font-weight:700;margin-bottom:6px">✅ Données Actives</div>
            <div style="color:#7B9EC8">📅 {n} périodes</div>
            <div style="color:#7B9EC8">📊 Fréquence: {str(ts.index.freq or 'W')}</div>
            <div style="color:#7B9EC8">🗓️ {ts.index[0].strftime('%Y-%m-%d')} → {ts.index[-1].strftime('%Y-%m-%d')}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:rgba(255,179,71,0.08);border:1px solid rgba(255,179,71,0.2);
                    border-radius:10px;padding:12px;font-size:12px">
            <div style="color:#FFB347;font-weight:700;margin-bottom:6px">⚠️ Aucune Donnée</div>
            <div style="color:#7B9EC8">→ Connecteurs pour importer</div>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.get("forecast_done"):
        model = st.session_state.get("forecast_model", "")
        from config import MODEL_NAMES
        label = MODEL_NAMES.get(model, model)
        m = st.session_state.get("all_metrics", {}).get(model, {})
        mape_val = m.get("mape", 0)
        st.markdown(f"""
        <div style="background:rgba(0,102,255,0.08);border:1px solid rgba(0,102,255,0.2);
                    border-radius:10px;padding:12px;font-size:12px;margin-top:8px">
            <div style="color:#5599FF;font-weight:700;margin-bottom:6px">🔮 Prévision Active</div>
            <div style="color:#7B9EC8">🏆 {label}</div>
            <div style="color:#7B9EC8">📏 MAPE: {mape_val:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="position:absolute;bottom:20px;left:0;right:0;text-align:center;font-size:10px;color:#2a4060;padding:0 16px">
        ForecastIQ Pro v2.0<br>Powered by Claude AI
    </div>
    """, unsafe_allow_html=True)


# ── Route to Page ──
ts = st.session_state.get("ts")
raw_df = st.session_state.get("raw_df")
mapping = st.session_state.get("mapping", {})
all_metrics = st.session_state.get("all_metrics", {})
active = st.session_state["active_page"]

# Build metrics summary for dashboard
metrics_summary = {}
if all_metrics:
    best_model = min(all_metrics, key=lambda k: all_metrics[k].get("wmape", 999))
    m = all_metrics.get(best_model, {})
    from config import MODEL_NAMES
    metrics_summary = {
        "best_model": MODEL_NAMES.get(best_model, best_model),
        "best_accuracy": m.get("accuracy", 0),
        "best_mape": m.get("mape", 0),
        "best_wmape": m.get("wmape", 0),
    }

if active == "Dashboard":
    from pages.dashboard import render
    render(ts, raw_df, mapping, metrics_summary)

elif active == "Prévision":
    from pages.forecast import render
    render(ts, raw_df, mapping)

elif active == "KPI & Rapports":
    from pages.kpi_reports import render
    render(ts, all_metrics)

elif active == "S&OP":
    from pages.sop import render
    render(ts, raw_df, mapping)

elif active == "Finance":
    from pages.finance import render
    render(ts, raw_df, mapping)

elif active == "Connecteurs":
    from pages.connectors import render
    render()

elif active == "Stock & Inventaire":
    from pages.inventory import render
    render(ts, raw_df, mapping)
