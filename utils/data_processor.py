import pandas as pd
import numpy as np
from io import StringIO, BytesIO
from typing import Optional


# Auto-mapping des colonnes possibles
DATE_ALIASES = [
    "date", "dt", "period", "week", "month", "year", "time", "mois", "semaine",
    "periode", "date_vente", "date_commande", "order_date", "sales_date",
    "fiscal_period", "invoice_date",
]

SALES_ALIASES = [
    "sales", "ventes", "qty", "quantity", "qte", "quantite", "demand", "demande",
    "revenue", "ca", "chiffre_affaires", "amount", "montant", "volume", "units",
    "forecast_qty", "actual", "realise", "sold_qty", "order_qty",
]

PRODUCT_ALIASES = [
    "product", "produit", "sku", "article", "item", "ref", "reference",
    "product_id", "product_name", "libelle", "designation", "code_article",
]

CATEGORY_ALIASES = [
    "category", "categorie", "family", "famille", "segment", "brand", "marque",
    "department", "departement", "division", "group", "groupe",
]

REGION_ALIASES = [
    "region", "zone", "territory", "territoire", "country", "pays", "market",
    "marche", "channel", "canal", "site", "depot",
]


def _find_column(df: pd.DataFrame, aliases: list) -> Optional[str]:
    cols_lower = {c.lower().replace(" ", "_"): c for c in df.columns}
    for alias in aliases:
        if alias in cols_lower:
            return cols_lower[alias]
    return None


def auto_map_columns(df: pd.DataFrame) -> dict:
    """Détecte automatiquement les colonnes clés."""
    mapping = {
        "date": _find_column(df, DATE_ALIASES),
        "sales": _find_column(df, SALES_ALIASES),
        "product": _find_column(df, PRODUCT_ALIASES),
        "category": _find_column(df, CATEGORY_ALIASES),
        "region": _find_column(df, REGION_ALIASES),
    }
    # Detect all numeric columns as potential additional metrics
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if mapping["sales"] in numeric_cols:
        numeric_cols.remove(mapping["sales"])
    mapping["additional_metrics"] = numeric_cols
    return mapping


def load_file(uploaded_file) -> Optional[pd.DataFrame]:
    """Charge CSV ou Excel."""
    if uploaded_file is None:
        return None
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".csv"):
            content = uploaded_file.read()
            # Detect delimiter
            sample = content[:2000].decode("utf-8", errors="ignore")
            delimiter = ";" if sample.count(";") > sample.count(",") else ","
            df = pd.read_csv(BytesIO(content), sep=delimiter, encoding="utf-8", on_bad_lines="skip")
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(BytesIO(uploaded_file.read()))
        else:
            return None
        df.columns = [str(c).strip() for c in df.columns]
        return df
    except Exception:
        return None


def prepare_time_series(df: pd.DataFrame, mapping: dict, freq: str = "W") -> pd.DataFrame:
    """Prépare une série temporelle propre depuis le dataframe."""
    date_col = mapping.get("date")
    sales_col = mapping.get("sales")
    if not date_col or not sales_col:
        return pd.DataFrame()

    ts = df[[date_col, sales_col]].copy()
    ts[date_col] = pd.to_datetime(ts[date_col], infer_datetime_format=True, errors="coerce")
    ts = ts.dropna(subset=[date_col])
    ts[sales_col] = pd.to_numeric(ts[sales_col], errors="coerce").fillna(0)
    ts = ts.groupby(date_col)[sales_col].sum().reset_index()
    ts = ts.sort_values(date_col)
    ts = ts.set_index(date_col)
    ts = ts.asfreq(freq, method="pad")
    ts.columns = ["y"]
    return ts


def generate_sample_data(n_periods: int = 104, freq: str = "W") -> pd.DataFrame:
    """Génère des données d'exemple réalistes."""
    np.random.seed(42)
    dates = pd.date_range("2022-01-01", periods=n_periods, freq=freq)
    trend = np.linspace(100, 160, n_periods)
    seasonality = 20 * np.sin(2 * np.pi * np.arange(n_periods) / 52)
    noise = np.random.normal(0, 8, n_periods)
    promo_effect = np.zeros(n_periods)
    for i in [10, 40, 60, 90]:
        if i < n_periods:
            promo_effect[i:i+3] = np.random.uniform(20, 50)
    sales = np.maximum(0, trend + seasonality + noise + promo_effect)
    products = np.random.choice(["SKU-001", "SKU-002", "SKU-003", "SKU-004"], n_periods)
    categories = {"SKU-001": "Electronics", "SKU-002": "Electronics", "SKU-003": "Clothing", "SKU-004": "Food"}
    regions = np.random.choice(["Nord", "Sud", "Est", "Ouest", "Paris"], n_periods)
    df = pd.DataFrame({
        "date": dates,
        "sales": sales.round(1),
        "product": products,
        "category": [categories[p] for p in products],
        "region": regions,
        "price": np.random.uniform(15, 80, n_periods).round(2),
        "stock": np.random.randint(50, 500, n_periods),
    })
    return df


def compute_revenue(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Calcule le CA si prix disponible."""
    sales_col = mapping.get("sales")
    if sales_col and "price" in df.columns:
        df["revenue"] = df[sales_col] * df["price"]
    return df
