# 🔮 ForecastIQ Pro

**Application de Prévision des Ventes** — Blue Luxury SaaS · 13 Modèles · Copilot IA

---

## 🚀 Démarrage Rapide

```bash
# Installation
bash install.sh

# Lancement
source venv/bin/activate
streamlit run app.py
```

→ Ouvrir **http://localhost:8501**

---

## ✨ Fonctionnalités

### 📊 7 Onglets
| Onglet | Description |
|--------|-------------|
| **Dashboard** | Vue d'ensemble · KPIs · Tendances · Alertes |
| **Prévision** | 13 modèles · Auto-sélection · Backtesting · IC 90% |
| **KPI & Rapports** | MAPE · WMAPE · Bias · R² · Radar · Rapport exécutif |
| **S&OP** | Plan demande · Capacité · Scénarios · Réconciliation |
| **Finance** | Prévision CA · Marge · Budget vs Réel · Waterfall |
| **Connecteurs** | CSV · Excel · ERP · Mapping auto · Export |
| **Stock & Inventaire** | Couverture · Stock sécurité · EOQ · ABC · Simulation |

### 🤖 13 Modèles de Prévision
1. Moving Average
2. Simple Exponential Smoothing (SES)
3. Double Exponential Smoothing (Holt)
4. Triple Exponential Smoothing (Holt-Winters)
5. ARIMA
6. SARIMA
7. Theta Method
8. Prophet (Meta)
9. Linear Regression
10. Ridge Regression
11. Random Forest
12. XGBoost
13. LightGBM

### 📏 KPIs Complets
- MAPE, WMAPE, sMAPE
- MAE, RMSE
- Bias, Bias%
- R² (coefficient de détermination)
- Accuracy (1 - MAPE)
- MASE (Mean Absolute Scaled Error)
- Tracking Signal

### 🤖 Copilot IA
- Popup en bas à droite sur **chaque onglet**
- Contexte automatique selon la page
- Propulsé par Claude (Anthropic)
- Configurez `ANTHROPIC_API_KEY` dans `.env`

---

## 📁 Structure

```
ForecastIQ/
├── app.py                  # Application principale
├── config.py               # Configuration
├── requirements.txt
├── install.sh
├── .env.example
├── .streamlit/
│   └── config.toml         # Thème Streamlit
├── models/
│   └── forecasting.py      # 13 modèles + backtesting + auto-sélection
├── pages/
│   ├── dashboard.py
│   ├── forecast.py
│   ├── kpi_reports.py
│   ├── sop.py
│   ├── finance.py
│   ├── connectors.py
│   └── inventory.py
├── utils/
│   ├── data_processor.py   # Import CSV/Excel + mapping auto
│   ├── metrics.py          # MAPE, WMAPE, Bias, R²...
│   └── ai_copilot.py       # Intégration Claude API
└── assets/
    └── style.css           # Thème bleu luxury SaaS
```

---

## ⚙️ Configuration

```env
# .env
ANTHROPIC_API_KEY=sk-ant-...
```

---

## 📊 Formats Données Acceptés

| Format | Séparateur | Encodage |
|--------|-----------|---------|
| CSV | `,` ou `;` | UTF-8 |
| Excel | — | `.xlsx` / `.xls` |

**Colonnes détectées automatiquement :** date, sales/ventes/qty, product/sku, category/famille, region/zone

---

*ForecastIQ Pro v2.0 — Powered by Claude AI (Anthropic)*
