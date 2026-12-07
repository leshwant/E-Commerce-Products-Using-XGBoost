"""Module 2.4: Model loading, demand prediction pipeline, price-grid evaluation, and SHAP explanations."""

from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

import config
from src import preprocessing


def model_files_ready() -> bool:
    """Check whether both the saved XGBoost JSON model and preprocessing artifacts exist."""
    return config.MODEL_PATH.exists() and config.MODEL_ARTIFACTS_PATH.exists()


def load_trained_pipeline() -> tuple[xgb.XGBRegressor, dict[str, Any]]:
    """Load the saved XGBoost model from xgboost_model.json and preprocessor artifacts."""
    if not model_files_ready():
        raise FileNotFoundError(
            "Trained model files not found. Run bootstrap or train the XGBoost model first."
        )
    model = xgb.XGBRegressor()
    model.load_model(str(config.MODEL_PATH))
    artifacts = joblib.load(config.MODEL_ARTIFACTS_PATH)
    return model, artifacts


def _prepare_feature_matrix(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
) -> pd.DataFrame:
    """Apply feature engineering and saved ColumnTransformer to raw product rows."""
    featured = preprocessing.engineer_features(df)
    req_cols = artifacts["numeric_features"] + artifacts["categorical_features"]
    X_raw = featured[req_cols].copy()
    transformed = artifacts["transformer"].transform(X_raw)
    return pd.DataFrame(transformed, columns=artifacts["feature_names"], index=featured.index)


def predict_demand_df(
    df: pd.DataFrame,
    model: xgb.XGBRegressor | None = None,
    artifacts: dict[str, Any] | None = None,
) -> np.ndarray:
    """Predict product demand units for a DataFrame of product records."""
    if model is None or artifacts is None:
        model, artifacts = load_trained_pipeline()
    X_mat = _prepare_feature_matrix(df, artifacts)
    preds = np.maximum(model.predict(X_mat), 0.0)
    return np.round(preds, 2)


def predict_single_product(
    product: dict[str, Any],
    model: xgb.XGBRegressor | None = None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict demand, stock-capped expected sales, revenue, and profit for one product."""
    if model is None or artifacts is None:
        model, artifacts = load_trained_pipeline()

    row_df = pd.DataFrame([product])
    predicted_demand = float(predict_demand_df(row_df, model=model, artifacts=artifacts)[0])
    stock = float(product.get("available_stock", 0))
    price = float(product["current_price"])
    cost = float(product["cost_price"])

    expected_sales = float(min(predicted_demand, max(stock, 0.0)))
    estimated_revenue = round(expected_sales * price, 2)
    estimated_profit = round(expected_sales * (price - cost), 2)

    return {
        "predicted_demand": round(predicted_demand, 2),
        "expected_sales": round(expected_sales, 2),
        "estimated_revenue": estimated_revenue,
        "estimated_profit": estimated_profit,
    }


def evaluate_price_grid(
    product: dict[str, Any],
    candidate_prices: np.ndarray,
    model: xgb.XGBRegressor | None = None,
    artifacts: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Evaluate predicted demand, expected sales, revenue, and profit across a grid of
    candidate selling prices in a single vectorized batch call.
    """
    if model is None or artifacts is None:
        model, artifacts = load_trained_pipeline()

    n = len(candidate_prices)
    grid_df = pd.DataFrame([product] * n)
    grid_df["current_price"] = np.round(candidate_prices.astype(float), 2)

    demands = predict_demand_df(grid_df, model=model, artifacts=artifacts)
    stock = float(product.get("available_stock", 0))
    cost = float(product["cost_price"])

    prices_rounded = grid_df["current_price"].values
    expected_sales = np.minimum(demands, max(stock, 0.0))
    revenue = expected_sales * prices_rounded
    profit = expected_sales * (prices_rounded - cost)
    margin_pct = ((prices_rounded - cost) / np.maximum(prices_rounded, 0.01)) * 100.0

    return pd.DataFrame(
        {
            "price": prices_rounded,
            "predicted_demand": np.round(demands, 2),
            "expected_sales": np.round(expected_sales, 2),
            "estimated_revenue": np.round(revenue, 2),
            "estimated_profit": np.round(profit, 2),
            "margin_pct": np.round(margin_pct, 2),
        }
    )


def explain_single_prediction(
    product: dict[str, Any],
    model: xgb.XGBRegressor | None = None,
    artifacts: dict[str, Any] | None = None,
    top_n: int = 12,
) -> dict[str, Any]:
    """Compute local SHAP feature contributions for a single product prediction."""
    if model is None or artifacts is None:
        model, artifacts = load_trained_pipeline()

    X_mat = _prepare_feature_matrix(pd.DataFrame([product]), artifacts)
    pred = float(np.maximum(model.predict(X_mat), 0.0)[0])

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_mat)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = float(np.ravel(base_value)[0])
        else:
            base_value = float(base_value)

        contrib = pd.DataFrame(
            {
                "feature": list(X_mat.columns),
                "shap_value": np.round(shap_vals[0], 3),
                "abs_shap": np.abs(shap_vals[0]),
            }
        )
        contrib = (
            contrib.sort_values("abs_shap", ascending=False)
            .head(top_n)
            .sort_values("shap_value", ascending=True)
            .reset_index(drop=True)
        )
        return {
            "predicted_demand": round(pred, 2),
            "base_value": round(base_value, 2),
            "contributions": contrib,
            "method": "SHAP TreeExplainer",
        }
    except Exception:
        # Clean fallback using global gain importance weighted directionally
        imp = artifacts.get("feature_importance", pd.DataFrame())
        if not imp.empty:
            top = imp.head(top_n).copy()
            top["shap_value"] = top["importance"]
            top["abs_shap"] = top["importance"]
            return {
                "predicted_demand": round(pred, 2),
                "base_value": round(pred, 2),
                "contributions": top[["feature", "shap_value", "abs_shap"]],
                "method": "XGBoost Gain Attribution (Fallback)",
            }
        return {
            "predicted_demand": round(pred, 2),
            "base_value": round(pred, 2),
            "contributions": pd.DataFrame(columns=["feature", "shap_value", "abs_shap"]),
            "method": "Unavailable",
        }
