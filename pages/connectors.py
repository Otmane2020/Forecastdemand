import streamlit as st
import pandas as pd
import numpy as np
from utils.data_processor import load_file, auto_map_columns, prepare_time_series, generate_sample_data
from utils.ai_copilot import render_copilot_popup
from config import COLORS


CONNECTOR_ICONS = {
    "CSV": "📄",
    "Excel": "📊",
    "ERP (SAP/Oracle)": "🏢",
    "Power BI": "📈",
    "Tableau": "📉",
    "Google Sheets": "📋",
    "API REST": "🔗",
    "Base de données": "🗄️",
}


def render():
    st.markdown("""
    <div class="page-header">
        <h1>🔌 Connecteurs & Import de Données</h1>
        <p>Import CSV · Excel · ERP · BI · API · Mapping automatique des champs</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📥 Import Fichier", "🔗 Connecteurs Tiers", "🗺️ Mapping Colonnes", "📤 Export"])

    with tab1:
        _render_file_import()

    with tab2:
        _render_third_party()

    with tab3:
        _render_mapping()

    with tab4:
        _render_export()

    context = "Onglet connecteurs: import/export données, mapping colonnes."
    render_copilot_popup("connectors", context)


def _render_file_import():
    st.markdown("### 📥 Import de Données")

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader(
            "Glissez votre fichier ici",
            type=["csv", "xlsx", "xls"],
            help="Formats acceptés: CSV (UTF-8, séparateur , ou ;), Excel (.xlsx/.xls)",
        )

        if uploaded:
            with st.spinner("Chargement en cours..."):
                df = load_file(uploaded)
            if df is not None and not df.empty:
                st.markdown(f'<div class="alert-success">✅ Fichier chargé : <b>{len(df)}</b> lignes × <b>{len(df.columns)}</b> colonnes</div>', unsafe_allow_html=True)
                st.session_state["raw_df"] = df
                mapping = auto_map_columns(df)
                st.session_state["mapping"] = mapping
                _display_mapping_result(mapping)
                freq = st.selectbox("Fréquence temporelle", ["W (Semaine)", "M (Mois)", "D (Jour)", "Q (Trimestre)"])
                freq_code = freq.split()[0]
                ts = prepare_time_series(df, mapping, freq=freq_code)
                if not ts.empty:
                    st.session_state["ts"] = ts
                    st.session_state["forecast_done"] = False
                    st.markdown(f'<div class="alert-success">✅ Série temporelle prête : <b>{len(ts)}</b> périodes ({freq_code})</div>', unsafe_allow_html=True)
                    st.dataframe(ts.tail(10), use_container_width=True)
                else:
                    st.markdown('<div class="alert-danger">❌ Impossible de construire la série. Vérifiez le mapping.</div>', unsafe_allow_html=True)
                    st.session_state["ts"] = None
            else:
                st.markdown('<div class="alert-danger">❌ Échec du chargement. Vérifiez le format du fichier.</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("#### 📝 Format Attendu")
        st.markdown("""
        <div style="background:var(--bg-card2);border:1px solid var(--border);border-radius:12px;padding:16px;font-size:12px;color:#7B9EC8">
            <b style="color:white">Colonnes détectées automatiquement :</b><br><br>
            📅 <b>Date</b> : date, dt, week, month...<br>
            📦 <b>Ventes</b> : sales, ventes, qty, demand...<br>
            🏷️ <b>Produit</b> : product, sku, article...<br>
            📂 <b>Catégorie</b> : category, famille...<br>
            🌍 <b>Région</b> : region, zone, canal...<br><br>
            <b style="color:white">Formats acceptés :</b><br>
            • CSV UTF-8 (sépar. , ou ;)<br>
            • Excel .xlsx / .xls<br>
            • Max 50MB
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 🔬 Données de Test")
        if st.button("📊 Générer données exemple", use_container_width=True):
            sample = generate_sample_data(104, "W")
            st.session_state["raw_df"] = sample
            mapping = auto_map_columns(sample)
            st.session_state["mapping"] = mapping
            ts = prepare_time_series(sample, mapping, freq="W")
            st.session_state["ts"] = ts
            st.session_state["forecast_done"] = False
            st.markdown(f'<div class="alert-success">✅ {len(sample)} lignes générées (2 ans hebdomadaire)</div>', unsafe_allow_html=True)

        if st.session_state.get("raw_df") is not None:
            csv = st.session_state["raw_df"].to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Télécharger données exemple", csv, "sample_data.csv", "text/csv")


def _display_mapping_result(mapping: dict):
    st.markdown("#### 🗺️ Mapping Auto-Détecté")
    field_icons = {"date": "📅", "sales": "📦", "product": "🏷️", "category": "📂", "region": "🌍"}
    cols = st.columns(5)
    for i, (field, col_name) in enumerate(mapping.items()):
        if field == "additional_metrics":
            continue
        icon = field_icons.get(field, "📌")
        status = "✅" if col_name else "❌"
        cols[i % 5].markdown(f"""
        <div style="text-align:center;padding:8px;background:var(--bg-card2);border:1px solid {'rgba(0,212,170,0.3)' if col_name else 'rgba(255,71,87,0.3)'};border-radius:10px">
            <div style="font-size:20px">{icon}</div>
            <div style="font-size:10px;color:#7B9EC8;text-transform:uppercase">{field}</div>
            <div style="font-size:12px;color:{'#00D4AA' if col_name else '#FF4757'};font-weight:600">{status} {col_name or 'Non trouvé'}</div>
        </div>
        """, unsafe_allow_html=True)


def _render_third_party():
    st.markdown("### 🔗 Connecteurs Disponibles")
    for name, icon in CONNECTOR_ICONS.items():
        is_active = name in ["CSV", "Excel"]
        status = "✅ Disponible" if is_active else "🔒 Pro / Bientôt"
        color = "#00D4AA" if is_active else "#7B9EC8"
        with st.container():
            c1, c2, c3 = st.columns([1, 6, 2])
            c1.markdown(f"<div style='font-size:32px;text-align:center;padding-top:8px'>{icon}</div>", unsafe_allow_html=True)
            c2.markdown(f"""
            <div style="padding:10px 0">
                <div style="font-size:14px;font-weight:600;color:white">{name}</div>
                <div style="font-size:12px;color:#7B9EC8">Intégration {'native' if is_active else 'via connecteur dédié'}</div>
            </div>
            """, unsafe_allow_html=True)
            c3.markdown(f"<div style='padding:12px 0;color:{color};font-size:12px;font-weight:600'>{status}</div>", unsafe_allow_html=True)
            st.markdown("<hr style='margin:4px 0'>", unsafe_allow_html=True)

    st.markdown("""
    <div class="alert-warning" style="margin-top:16px">
        🔑 Les connecteurs ERP/BI nécessitent une licence Pro. Contactez votre administrateur.
    </div>
    """, unsafe_allow_html=True)


def _render_mapping():
    st.markdown("### 🗺️ Configuration Manuelle du Mapping")
    raw_df = st.session_state.get("raw_df")
    if raw_df is None:
        st.markdown('<div class="alert-warning">⚠️ Importez d\'abord un fichier.</div>', unsafe_allow_html=True)
        return

    cols = ["— Non mappé —"] + list(raw_df.columns)
    mapping = st.session_state.get("mapping", {})

    col1, col2 = st.columns(2)
    with col1:
        date_col = st.selectbox("📅 Colonne Date", cols, index=cols.index(mapping.get("date")) if mapping.get("date") in cols else 0)
        sales_col = st.selectbox("📦 Colonne Ventes", cols, index=cols.index(mapping.get("sales")) if mapping.get("sales") in cols else 0)
        product_col = st.selectbox("🏷️ Colonne Produit", cols, index=cols.index(mapping.get("product")) if mapping.get("product") in cols else 0)
    with col2:
        category_col = st.selectbox("📂 Colonne Catégorie", cols, index=cols.index(mapping.get("category")) if mapping.get("category") in cols else 0)
        region_col = st.selectbox("🌍 Colonne Région", cols, index=cols.index(mapping.get("region")) if mapping.get("region") in cols else 0)
        freq = st.selectbox("⏱️ Fréquence", ["W", "M", "D", "Q"], index=0)

    if st.button("✅ Appliquer le Mapping", use_container_width=True):
        new_mapping = {
            "date": date_col if date_col != "— Non mappé —" else None,
            "sales": sales_col if sales_col != "— Non mappé —" else None,
            "product": product_col if product_col != "— Non mappé —" else None,
            "category": category_col if category_col != "— Non mappé —" else None,
            "region": region_col if region_col != "— Non mappé —" else None,
        }
        st.session_state["mapping"] = new_mapping
        ts = prepare_time_series(raw_df, new_mapping, freq=freq)
        st.session_state["ts"] = ts
        st.session_state["forecast_done"] = False
        if not ts.empty:
            st.markdown(f'<div class="alert-success">✅ Mapping appliqué · Série: {len(ts)} périodes</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="alert-danger">❌ Mapping invalide. Vérifiez les colonnes.</div>', unsafe_allow_html=True)

    # Preview
    if raw_df is not None:
        st.markdown("#### 👁️ Aperçu des Données")
        st.dataframe(raw_df.head(20), use_container_width=True)


def _render_export():
    st.markdown("### 📤 Export des Données")

    raw_df = st.session_state.get("raw_df")
    ts = st.session_state.get("ts")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📋 Export Données Brutes")
        if raw_df is not None:
            csv = raw_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ CSV Données Brutes", csv, "donnees_brutes.csv", "text/csv", use_container_width=True)
            try:
                import io
                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                    raw_df.to_excel(writer, index=False, sheet_name="Données")
                st.download_button("⬇️ Excel Données Brutes", buffer.getvalue(), "donnees_brutes.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
            except Exception:
                pass
        else:
            st.info("Aucune donnée brute disponible.")

    with col2:
        st.markdown("#### 📈 Export Série Temporelle")
        if ts is not None and not ts.empty:
            ts_export = ts.copy()
            ts_export.index.name = "date"
            csv = ts_export.to_csv().encode("utf-8")
            st.download_button("⬇️ CSV Série Temporelle", csv, "serie_temporelle.csv", "text/csv", use_container_width=True)
        else:
            st.info("Aucune série temporelle disponible.")

    # Forecast export
    forecast_vals = st.session_state.get("forecast_vals")
    if forecast_vals is not None:
        st.markdown("#### 🔮 Export Prévisions")
        ts_obj = st.session_state.get("ts")
        if ts_obj is not None:
            last_date = ts_obj.index[-1]
            freq = ts_obj.index.freq or "W"
            dates = pd.date_range(last_date, periods=len(forecast_vals) + 1, freq=freq)[1:]
            fdf = pd.DataFrame({"date": dates, "prevision": forecast_vals.round(2)})
            csv = fdf.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ CSV Prévisions", csv, "previsions_export.csv", "text/csv", use_container_width=True)
