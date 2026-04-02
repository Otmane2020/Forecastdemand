import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

APP_NAME = "ForecastIQ Pro"
APP_VERSION = "2.0"

MODEL_NAMES = {
    "arima": "ARIMA",
    "sarima": "SARIMA",
    "ses": "Simple Exponential Smoothing",
    "des": "Double Exponential Smoothing (Holt)",
    "tes": "Triple Exponential Smoothing (Holt-Winters)",
    "prophet": "Prophet (Meta)",
    "theta": "Theta Method",
    "linear": "Linear Regression",
    "ridge": "Ridge Regression",
    "rf": "Random Forest",
    "xgboost": "XGBoost",
    "lgbm": "LightGBM",
    "moving_avg": "Moving Average",
}

METRIC_LABELS = {
    "mape": "MAPE",
    "wmape": "WMAPE",
    "mae": "MAE",
    "rmse": "RMSE",
    "bias": "Bias",
    "r2": "R²",
    "accuracy": "Accuracy",
    "smape": "sMAPE",
    "mase": "MASE",
    "coverage": "Couverture de stock (jours)",
}

FORECAST_HORIZONS = [4, 8, 12, 13, 26, 52]

COLORS = {
    "primary": "#0066FF",
    "secondary": "#003399",
    "accent": "#00AAFF",
    "dark": "#000B1E",
    "card": "#0A1628",
    "success": "#00D4AA",
    "warning": "#FFB347",
    "danger": "#FF4757",
}
