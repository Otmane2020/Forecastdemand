import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.metrics import stock_coverage, safety_stock
from utils.ai_copilot import render_copilot_popup
from config import COLORS


def render(ts: pd.DataFrame, raw_df: pd.DataFrame, mapping: dict):
    st.markdown("""
    <div class="page-header">
        <h1>📦 Stock & Inventaire</h1>
        <p>Couverture de stock · Stock de sécurité · Ruptures · Optimisation</p>
    </div>
    """, unsafe_allow_html=True)

    if ts is None or ts.empty:
        st.markdown('<div class="alert-warning">⚠️ Aucune donnée chargée.</div>', unsafe_allow_html=True)
        render_copilot_popup("inventory")
        return

    vals = ts["y"].values
    avg_demand = vals[-13:].mean() if len(vals) >= 13 else vals.mean()
    std_demand = vals[-13:].std() if len(vals) >= 13 else vals.std()

    # ── Config Stock ──
    st.markdown("### ⚙️ Paramètres de Stock")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        stock_actuel = st.number_input("Stock Actuel (unités)", value=max(100, avg_demand * 4), step=10.0)
    with col2:
        lead_time = st.number_input("Délai Appro (périodes)", value=2, min_value=1, max_value=26)
    with col3:
        service_level = st.selectbox("Niveau de Service", [0.90, 0.95, 0.98, 0.99], index=1, format_func=lambda x: f"{x*100:.0f}%")
    with col4:
        holding_cost_pct = st.number_input("Coût Stockage (%/an)", value=25.0, step=1.0)
    with col5:
        order_cost = st.number_input("Coût Commande (€)", value=150.0, step=10.0)

    # ── KPI Stock ──
    ss = safety_stock(std_demand, lead_time, service_level)
    coverage = stock_coverage(stock_actuel, avg_demand)
    reorder_point = avg_demand * lead_time + ss
    eoq = _compute_eoq(avg_demand * 52, order_cost, holding_cost_pct / 100 * 10)  # assume price=10

    c1, c2, c3, c4, c5 = st.columns(5)
    _kpi(c1, "Stock Actuel", f"{stock_actuel:.0f}", "unités", "#0066FF")
    _kpi(c2, "Couverture", f"{coverage:.1f} P", "périodes de stock", "#00AAFF" if coverage > lead_time * 2 else "#FFB347")
    _kpi(c3, "Stock Sécurité", f"{ss:.0f}", f"Svc {service_level*100:.0f}%", "#00D4AA")
    _kpi(c4, "Point de Commande", f"{reorder_point:.0f}", "unités (ROP)", "#FFB347")
    _kpi(c5, "EOQ", f"{eoq:.0f}", "qté économique", "#7B9EC8")

    # ── Alertes Stock ──
    alerts = _generate_stock_alerts(stock_actuel, avg_demand, coverage, lead_time, ss)
    for a in alerts:
        st.markdown(f'<div class="alert-{a["type"]}">{a["icon"]} {a["msg"]}</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── Charts ──
    col_sim, col_dist = st.columns([2, 1])

    with col_sim:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">📊 Simulation Niveau de Stock</div>', unsafe_allow_html=True)
        _render_stock_simulation(ts, stock_actuel, avg_demand, ss, reorder_point, lead_time)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_dist:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">🎯 Analyse ABC</div>', unsafe_allow_html=True)
        _render_abc_analysis(raw_df, mapping)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Inventory Forecast ──
    st.markdown("### 🔮 Prévision Stocks 13 Semaines")
    _render_inventory_forecast(ts, stock_actuel, avg_demand, ss, reorder_point, lead_time)

    # ── EOQ / Wilson Table ──
    st.markdown("### 📐 Optimisation Wilson (EOQ)")
    _render_eoq_table(avg_demand, order_cost, holding_cost_pct)

    context = f"Stock actuel: {stock_actuel:.0f}u, Couverture: {coverage:.1f}P, Sécurité: {ss:.0f}u, ROP: {reorder_point:.0f}u, EOQ: {eoq:.0f}u"
    render_copilot_popup("inventory", context)


def _kpi(col, label, value, subtitle, color):
    col.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="font-size:20px;color:{color}">{value}</div>
        <div style="font-size:10px;color:#4a6080;margin-top:4px">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def _compute_eoq(annual_demand, order_cost, holding_cost_per_unit):
    if holding_cost_per_unit <= 0 or annual_demand <= 0:
        return 0
    return np.sqrt(2 * annual_demand * order_cost / holding_cost_per_unit)


def _generate_stock_alerts(stock, avg, coverage, lead_time, ss):
    alerts = []
    if stock < ss:
        alerts.append({"type": "danger", "icon": "🚨", "msg": f"RUPTURE IMMINENTE : Stock ({stock:.0f}) < Stock sécurité ({ss:.0f}). Passez commande IMMÉDIATEMENT."})
    elif stock < avg * lead_time + ss:
        alerts.append({"type": "warning", "icon": "⚠️", "msg": f"POINT DE COMMANDE ATTEINT : Stock ({stock:.0f}) < ROP ({avg*lead_time+ss:.0f}). Commande recommandée."})
    elif coverage > 26:
        alerts.append({"type": "warning", "icon": "📦", "msg": f"SURSTOCK : Couverture {coverage:.0f} périodes. Risque d'obsolescence. Évaluez une démarque."})
    else:
        alerts.append({"type": "success", "icon": "✅", "msg": f"Niveau de stock optimal : {coverage:.1f} périodes de couverture."})
    return alerts


def _render_stock_simulation(ts, stock_actuel, avg_demand, ss, rop, lead_time):
    n = 26
    sim_stock = [stock_actuel]
    vals = ts["y"].values
    demands = vals[-n:] if len(vals) >= n else np.full(n, avg_demand)
    for i in range(1, n):
        s = sim_stock[-1] - demands[i - 1]
        if s < rop:
            s += avg_demand * 4  # reorder
        sim_stock.append(max(0, s))

    dates = ts.index[-n:] if len(ts) >= n else pd.date_range(ts.index[-1], periods=n, freq="W")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=sim_stock,
        name="Niveau de Stock",
        line=dict(color=COLORS["primary"], width=2),
        fill="tozeroy", fillcolor="rgba(0,102,255,0.08)"
    ))
    fig.add_hline(y=ss, line_color=COLORS["danger"], line_dash="dash", annotation_text=f"Stock Sécurité {ss:.0f}")
    fig.add_hline(y=rop, line_color=COLORS["warning"], line_dash="dot", annotation_text=f"ROP {rop:.0f}")
    _style_fig(fig, 300)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_abc_analysis(raw_df, mapping):
    product_col = mapping.get("product")
    sales_col = mapping.get("sales")
    if raw_df is None or not product_col or not sales_col:
        st.info("Données produit non disponibles.")
        return
    if product_col not in raw_df.columns or sales_col not in raw_df.columns:
        st.info("Colonnes produit/ventes non disponibles.")
        return

    grp = raw_df.groupby(product_col)[sales_col].sum().sort_values(ascending=False)
    grp_pct = (grp.cumsum() / grp.sum() * 100)

    def abc_class(pct):
        if pct <= 70: return "A"
        elif pct <= 90: return "B"
        return "C"

    classes = [abc_class(p) for p in grp_pct]
    colors = {"A": COLORS["primary"], "B": COLORS["warning"], "C": "#334466"}

    fig = go.Figure(go.Bar(
        x=grp.index[:20],
        y=grp.values[:20],
        marker_color=[colors.get(c, "#334466") for c in classes[:20]],
        text=classes[:20],
        textposition="outside",
    ))
    _style_fig(fig, 270)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_inventory_forecast(ts, stock_actuel, avg_demand, ss, rop, lead_time):
    horizon = 13
    last_date = ts.index[-1]
    freq = ts.index.freq or "W"
    dates = pd.date_range(last_date, periods=horizon + 1, freq=freq)[1:]

    forecast_vals = st.session_state.get("forecast_vals")
    if forecast_vals is not None and len(forecast_vals) >= horizon:
        demands = forecast_vals[:horizon]
    else:
        demands = np.full(horizon, avg_demand)

    sim = [stock_actuel]
    orders = [0]
    for d in demands[:-1]:
        s = sim[-1] - d
        order = avg_demand * 4 if s < rop else 0
        sim.append(max(0, s) + order)
        orders.append(order)
    orders.append(0)

    fig = make_subplots(rows=2, cols=1, row_heights=[0.65, 0.35], shared_xaxes=True, vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=dates, y=sim, name="Stock Prévu", line=dict(color=COLORS["primary"], width=2), fill="tozeroy", fillcolor="rgba(0,102,255,0.08)"), row=1, col=1)
    fig.add_hline(y=ss, line_color=COLORS["danger"], line_dash="dash", row=1, col=1)
    fig.add_hline(y=rop, line_color=COLORS["warning"], line_dash="dot", row=1, col=1)
    fig.add_trace(go.Bar(x=dates, y=demands, name="Demande Prévue", marker_color="rgba(0,170,255,0.5)"), row=2, col=1)
    fig.add_trace(go.Bar(x=dates, y=orders, name="Commandes", marker_color="rgba(0,212,170,0.5)"), row=2, col=1)

    fig.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#7B9EC8", size=11),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10), orientation="h", yanchor="bottom", y=1.02),
        xaxis2=dict(gridcolor="rgba(0,102,255,0.1)"),
        yaxis=dict(gridcolor="rgba(0,102,255,0.1)"),
        yaxis2=dict(gridcolor="rgba(0,102,255,0.1)"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Table
    df = pd.DataFrame({
        "Période": dates.strftime("%Y-%m-%d"),
        "Demande Prévue": demands.round(0),
        "Stock Prévu": np.array(sim).round(0),
        "Commande Suggérée": np.array(orders).round(0),
        "Statut": ["🔴 Rupture" if s < ss else ("🟡 Alerte" if s < rop else "🟢 OK") for s in sim],
    })
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_eoq_table(avg_demand, order_cost, holding_cost_pct):
    annual_demand = avg_demand * 52
    price_range = [5, 10, 20, 30, 50, 80, 100]
    rows = []
    for price in price_range:
        h = holding_cost_pct / 100 * price
        eoq = _compute_eoq(annual_demand, order_cost, h)
        n_orders = annual_demand / eoq if eoq > 0 else 0
        cycle_stock = eoq / 2
        total_cost = n_orders * order_cost + cycle_stock * h
        rows.append({
            "Prix Unit. (€)": price,
            "EOQ (unités)": round(eoq),
            "Nb Commandes/An": round(n_orders, 1),
            "Stock Cycle Moy.": round(cycle_stock),
            "Coût Total Annuel (€)": round(total_cost),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _style_fig(fig, height=300):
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
