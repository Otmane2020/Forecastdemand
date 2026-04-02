import numpy as np
import pandas as pd
import warnings
from typing import Tuple, Optional
warnings.filterwarnings("ignore")


def _lag_features(series: np.ndarray, lags: list = [1, 2, 4, 8, 13, 26]) -> Tuple[np.ndarray, np.ndarray]:
    """Crée des features lag pour les modèles ML."""
    max_lag = max(lags)
    X, y = [], []
    for i in range(max_lag, len(series)):
        row = [series[i - lag] for lag in lags]
        X.append(row)
        y.append(series[i])
    return np.array(X), np.array(y)


# ─────────────── 1. MOVING AVERAGE ───────────────
def forecast_moving_avg(series: pd.Series, horizon: int, window: int = 4) -> np.ndarray:
    w = min(window, len(series))
    level = series.values[-w:].mean()
    return np.full(horizon, level)


# ─────────────── 2. SIMPLE EXPONENTIAL SMOOTHING ───────────────
def forecast_ses(series: pd.Series, horizon: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing
    model = SimpleExpSmoothing(series.values, initialization_method="estimated").fit(optimized=True)
    return model.forecast(horizon)


# ─────────────── 3. DOUBLE EXPONENTIAL SMOOTHING (HOLT) ───────────────
def forecast_des(series: pd.Series, horizon: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import Holt
    model = Holt(series.values, initialization_method="estimated").fit(optimized=True)
    return model.forecast(horizon)


# ─────────────── 4. TRIPLE EXPONENTIAL SMOOTHING (HOLT-WINTERS) ───────────────
def forecast_tes(series: pd.Series, horizon: int, seasonal_periods: int = 52) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    sp = min(seasonal_periods, max(2, len(series) // 2))
    try:
        model = ExponentialSmoothing(
            series.values,
            trend="add",
            seasonal="add",
            seasonal_periods=sp,
            initialization_method="estimated",
        ).fit(optimized=True)
        return model.forecast(horizon)
    except Exception:
        return forecast_des(series, horizon)


# ─────────────── 5. ARIMA ───────────────
def forecast_arima(series: pd.Series, horizon: int) -> np.ndarray:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    vals = series.values.astype(float)
    # Auto order selection (simplified)
    d = 0
    try:
        if adfuller(vals)[1] > 0.05:
            d = 1
    except Exception:
        d = 1
    for p in [2, 1, 3]:
        for q in [1, 0, 2]:
            try:
                model = ARIMA(vals, order=(p, d, q)).fit()
                return model.forecast(steps=horizon)
            except Exception:
                continue
    return forecast_ses(series, horizon)


# ─────────────── 6. SARIMA ───────────────
def forecast_sarima(series: pd.Series, horizon: int, m: int = 52) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    m = min(m, max(2, len(series) // 3))
    try:
        model = SARIMAX(
            series.values,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 0, m),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        return model.forecast(steps=horizon)
    except Exception:
        return forecast_arima(series, horizon)


# ─────────────── 7. THETA METHOD ───────────────
def forecast_theta(series: pd.Series, horizon: int) -> np.ndarray:
    vals = series.values.astype(float)
    n = len(vals)
    # Theta=2: decomposition of SES and linear trend
    alpha = 0.1
    ses = np.zeros(n)
    ses[0] = vals[0]
    for i in range(1, n):
        ses[i] = alpha * vals[i] + (1 - alpha) * ses[i - 1]
    # Linear trend
    x = np.arange(n)
    slope, intercept = np.polyfit(x, vals, 1)
    trend_fcast = intercept + slope * np.arange(n, n + horizon)
    ses_fcast = np.full(horizon, ses[-1])
    return (ses_fcast + trend_fcast) / 2


# ─────────────── 8. PROPHET ───────────────
def forecast_prophet(series: pd.Series, horizon: int) -> np.ndarray:
    try:
        from prophet import Prophet
        df = pd.DataFrame({"ds": series.index, "y": series.values})
        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            interval_width=0.8,
        )
        m.fit(df)
        future = m.make_future_dataframe(periods=horizon, freq=series.index.freq or "W")
        forecast = m.predict(future)
        return forecast["yhat"].values[-horizon:]
    except Exception:
        return forecast_tes(series, horizon)


# ─────────────── 9. LINEAR REGRESSION ───────────────
def forecast_linear(series: pd.Series, horizon: int) -> np.ndarray:
    from sklearn.linear_model import LinearRegression
    vals = series.values.astype(float)
    lags = [1, 2, 4, 8, 13]
    X, y = _lag_features(vals, lags)
    if len(X) < 5:
        return forecast_moving_avg(series, horizon)
    reg = LinearRegression().fit(X, y)
    predictions = []
    history = list(vals)
    for _ in range(horizon):
        row = [[history[-lag] for lag in lags]]
        pred = reg.predict(row)[0]
        predictions.append(max(0, pred))
        history.append(pred)
    return np.array(predictions)


# ─────────────── 10. RIDGE REGRESSION ───────────────
def forecast_ridge(series: pd.Series, horizon: int) -> np.ndarray:
    from sklearn.linear_model import Ridge
    vals = series.values.astype(float)
    lags = [1, 2, 4, 8, 13]
    X, y = _lag_features(vals, lags)
    if len(X) < 5:
        return forecast_moving_avg(series, horizon)
    reg = Ridge(alpha=1.0).fit(X, y)
    predictions = []
    history = list(vals)
    for _ in range(horizon):
        row = [[history[-lag] for lag in lags]]
        pred = reg.predict(row)[0]
        predictions.append(max(0, pred))
        history.append(pred)
    return np.array(predictions)


# ─────────────── 11. RANDOM FOREST ───────────────
def forecast_rf(series: pd.Series, horizon: int) -> np.ndarray:
    from sklearn.ensemble import RandomForestRegressor
    vals = series.values.astype(float)
    lags = [1, 2, 4, 8, 13, 26]
    X, y = _lag_features(vals, lags)
    if len(X) < 10:
        return forecast_moving_avg(series, horizon)
    reg = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
    predictions = []
    history = list(vals)
    for _ in range(horizon):
        row = [[history[-lag] for lag in lags]]
        pred = reg.predict(row)[0]
        predictions.append(max(0, pred))
        history.append(pred)
    return np.array(predictions)


# ─────────────── 12. XGBOOST ───────────────
def forecast_xgboost(series: pd.Series, horizon: int) -> np.ndarray:
    try:
        import xgboost as xgb
        vals = series.values.astype(float)
        lags = [1, 2, 4, 8, 13, 26]
        X, y = _lag_features(vals, lags)
        if len(X) < 10:
            return forecast_moving_avg(series, horizon)
        reg = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
            verbosity=0,
        ).fit(X, y)
        predictions = []
        history = list(vals)
        for _ in range(horizon):
            row = [[history[-lag] for lag in lags]]
            pred = reg.predict(row)[0]
            predictions.append(max(0, pred))
            history.append(pred)
        return np.array(predictions)
    except Exception:
        return forecast_rf(series, horizon)


# ─────────────── 13. LIGHTGBM ───────────────
def forecast_lgbm(series: pd.Series, horizon: int) -> np.ndarray:
    try:
        import lightgbm as lgb
        vals = series.values.astype(float)
        lags = [1, 2, 4, 8, 13, 26]
        X, y = _lag_features(vals, lags)
        if len(X) < 10:
            return forecast_moving_avg(series, horizon)
        reg = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
            verbose=-1,
        ).fit(X, y)
        predictions = []
        history = list(vals)
        for _ in range(horizon):
            row = [[history[-lag] for lag in lags]]
            pred = reg.predict(row)[0]
            predictions.append(max(0, pred))
            history.append(pred)
        return np.array(predictions)
    except Exception:
        return forecast_xgboost(series, horizon)


# ─────────────── REGISTRY ───────────────
MODEL_REGISTRY = {
    "moving_avg": forecast_moving_avg,
    "ses": forecast_ses,
    "des": forecast_des,
    "tes": forecast_tes,
    "arima": forecast_arima,
    "sarima": forecast_sarima,
    "theta": forecast_theta,
    "prophet": forecast_prophet,
    "linear": forecast_linear,
    "ridge": forecast_ridge,
    "rf": forecast_rf,
    "xgboost": forecast_xgboost,
    "lgbm": forecast_lgbm,
}


def run_model(model_key: str, series: pd.Series, horizon: int, **kwargs) -> np.ndarray:
    fn = MODEL_REGISTRY.get(model_key)
    if fn is None:
        raise ValueError(f"Modèle inconnu: {model_key}")
    try:
        result = fn(series, horizon, **kwargs)
        return np.maximum(0, np.array(result, dtype=float))
    except Exception as e:
        print(f"Erreur {model_key}: {e}")
        return np.full(horizon, series.values[-4:].mean())


def backtesting(series: pd.Series, model_key: str, n_splits: int = 5, horizon: int = 13) -> Tuple[np.ndarray, np.ndarray]:
    """Walk-forward validation."""
    vals = series.values.astype(float)
    n = len(vals)
    min_train = max(26, n // 3)
    step = max(1, (n - min_train - horizon) // n_splits)

    all_actual, all_pred = [], []
    for i in range(n_splits):
        end = min_train + i * step
        if end + horizon > n:
            break
        train = series.iloc[:end]
        actual = vals[end: end + horizon]
        try:
            pred = run_model(model_key, train, horizon)
            all_actual.extend(actual)
            all_pred.extend(pred[:len(actual)])
        except Exception:
            continue
    return np.array(all_actual), np.array(all_pred)


def auto_select_best_model(series: pd.Series, horizon: int, n_splits: int = 3) -> Tuple[str, dict]:
    """Sélectionne automatiquement le meilleur modèle par backtesting."""
    from utils.metrics import compute_all_metrics, rank_models

    # Modèles rapides à tester pour l'auto-sélection
    candidate_models = ["moving_avg", "ses", "tes", "arima", "theta", "linear", "rf", "xgboost"]

    metrics_dict = {}
    for model_key in candidate_models:
        actual, pred = backtesting(series, model_key, n_splits=n_splits, horizon=horizon)
        if len(actual) > 0 and len(pred) > 0:
            metrics_dict[model_key] = compute_all_metrics(actual, pred)

    if not metrics_dict:
        return "moving_avg", {}

    ranking = rank_models(metrics_dict)
    best = ranking.iloc[0]["model"]
    return best, metrics_dict
