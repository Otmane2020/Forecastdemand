import numpy as np
import pandas as pd
from typing import Optional


def mape(actual: np.ndarray, forecast: np.ndarray) -> float:
    mask = actual != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask])) * 100)


def wmape(actual: np.ndarray, forecast: np.ndarray) -> float:
    total = np.sum(np.abs(actual))
    if total == 0:
        return np.nan
    return float(np.sum(np.abs(actual - forecast)) / total * 100)


def smape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = (np.abs(actual) + np.abs(forecast)) / 2
    mask = denom != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(actual[mask] - forecast[mask]) / denom[mask]) * 100)


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(forecast - actual))


def bias_pct(actual: np.ndarray, forecast: np.ndarray) -> float:
    total = np.sum(np.abs(actual))
    if total == 0:
        return np.nan
    return float(np.sum(forecast - actual) / total * 100)


def r2_score(actual: np.ndarray, forecast: np.ndarray) -> float:
    ss_res = np.sum((actual - forecast) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)


def accuracy(actual: np.ndarray, forecast: np.ndarray) -> float:
    m = mape(actual, forecast)
    if np.isnan(m):
        return np.nan
    return max(0.0, 100.0 - m)


def mase(actual: np.ndarray, forecast: np.ndarray, seasonal_period: int = 1) -> float:
    n = len(actual)
    if n <= seasonal_period:
        return np.nan
    naive_errors = np.abs(actual[seasonal_period:] - actual[:-seasonal_period])
    scale = np.mean(naive_errors)
    if scale == 0:
        return np.nan
    return float(np.mean(np.abs(actual - forecast)) / scale)


def tracking_signal(actual: np.ndarray, forecast: np.ndarray) -> float:
    errors = actual - forecast
    cumsum = np.cumsum(errors)
    mad = np.mean(np.abs(errors))
    if mad == 0:
        return 0.0
    return float(cumsum[-1] / mad)


def compute_all_metrics(actual: np.ndarray, forecast: np.ndarray) -> dict:
    actual = np.array(actual, dtype=float)
    forecast = np.array(forecast, dtype=float)
    return {
        "mape": round(mape(actual, forecast), 2),
        "wmape": round(wmape(actual, forecast), 2),
        "smape": round(smape(actual, forecast), 2),
        "mae": round(mae(actual, forecast), 2),
        "rmse": round(rmse(actual, forecast), 2),
        "bias": round(bias(actual, forecast), 2),
        "bias_pct": round(bias_pct(actual, forecast), 2),
        "r2": round(r2_score(actual, forecast), 4),
        "accuracy": round(accuracy(actual, forecast), 2),
        "mase": round(mase(actual, forecast), 4),
        "tracking_signal": round(tracking_signal(actual, forecast), 4),
    }


def rank_models(metrics_dict: dict) -> pd.DataFrame:
    """Classe les modèles par score composite (meilleur = WMAPE bas + Accuracy haut + R² haut)."""
    rows = []
    for model_name, m in metrics_dict.items():
        wmape_val = m.get("wmape", 100)
        acc_val = m.get("accuracy", 0)
        r2_val = m.get("r2", -1)
        # Score composite : lower is better
        score = (wmape_val * 0.5) - (acc_val * 0.3) - (r2_val * 20)
        rows.append({"model": model_name, "score": score, **m})
    df = pd.DataFrame(rows).sort_values("score").reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


def stock_coverage(stock: float, avg_demand: float) -> float:
    if avg_demand <= 0:
        return np.inf
    return stock / avg_demand


def safety_stock(std_demand: float, lead_time: float, service_level: float = 0.95) -> float:
    z = {0.90: 1.28, 0.95: 1.645, 0.98: 2.054, 0.99: 2.326}.get(service_level, 1.645)
    return z * std_demand * np.sqrt(lead_time)
