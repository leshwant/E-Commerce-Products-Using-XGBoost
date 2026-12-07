"""Module 2.1, 2.2, 2.3: XGBoost demand forecasting model training, tuning, validation, and saving."""

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score

import config
from src import database, preprocessing


NEGATIVE_MONOTONE_FEATURES = {
    "current_price",
    "price_to_competitor_ratio",
    "price_gap",
    "price_gap_pct",
    "margin_per_unit",
    "gross_margin_pct",
    "effective_price",
    "effective_price_to_comp",
}

POSITIVE_MONOTONE_FEATURES = {
    "competitor_price",
    "customer_ratings",
    "discount_percentage",
    "season_demand_index",
}


def build_monotone_constraints(feature_names: list[str], enabled: bool = True) -> tuple[int, ...]:
    """
    Construct economic monotonicity constraints for XGBoost.
    Higher price/ratio must not raise demand (-1); higher rating/discount/competitor_price
    must not lower demand (+1).
    """
    if not enabled:
        return tuple(0 for _ in feature_names)
    constraints = []
    for fname in feature_names:
        if fname in NEGATIVE_MONOTONE_FEATURES:
            constraints.append(-1)
        elif fname in POSITIVE_MONOTONE_FEATURES:
            constraints.append(1)
        else:
            constraints.append(0)
    return tuple(constraints)


def _extract_feature_importance(model: xgb.XGBRegressor, feature_names: list[str]) -> pd.DataFrame:
    """Extract XGBoost gain, weight, cover, and normalized scikit-learn feature importance."""
    booster = model.get_booster()
    gain_map = booster.get_score(importance_type="gain")
    weight_map = booster.get_score(importance_type="weight")
    cover_map = booster.get_score(importance_type="cover")

    # Map both exact feature names and f0..fN fallback keys
    rows = []
    sk_imp = model.feature_importances_
    for idx, fname in enumerate(feature_names):
        fkey = f"f{idx}"
        gain = float(gain_map.get(fname, gain_map.get(fkey, 0.0)))
        weight = float(weight_map.get(fname, weight_map.get(fkey, 0.0)))
        cover = float(cover_map.get(fname, cover_map.get(fkey, 0.0)))
        rows.append(
            {
                "feature": fname,
                "importance": float(sk_imp[idx]) if idx < len(sk_imp) else 0.0,
                "gain": gain,
                "weight": weight,
                "cover": cover,
            }
        )
    imp_df = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp_df


def compute_shap_summary(
    model: xgb.XGBRegressor,
    X_sample: pd.DataFrame,
    max_rows: int = 200,
) -> tuple[pd.DataFrame | None, str | None]:
    """Compute global SHAP feature attributions using TreeExplainer when practical."""
    try:
        import shap

        sample = X_sample.iloc[: min(len(X_sample), max_rows)]
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        mean_abs = np.abs(shap_vals).mean(axis=0)
        mean_signed = shap_vals.mean(axis=0)
        df_shap = (
            pd.DataFrame(
                {
                    "feature": list(sample.columns),
                    "mean_abs_shap": mean_abs,
                    "mean_shap": mean_signed,
                }
            )
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        return df_shap, None
    except Exception as exc:
        return None, str(exc)


def train_xgboost_model(
    df: pd.DataFrame,
    selected_numeric: list[str] | None = None,
    selected_categorical: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_numeric: bool = True,
    use_monotone_constraints: bool = True,
    use_tuning: bool = False,
    n_iter: int = 16,
    cv_folds: int = 5,
    custom_params: dict[str, Any] | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """
    Train, validate, evaluate, and save the XGBoost demand forecasting pipeline.
    Returns evaluation metrics, predictions DataFrame, feature importance, and SHAP summary.
    """
    prep = preprocessing.prepare_training_data(
        cleaned_df=df,
        selected_numeric=selected_numeric,
        selected_categorical=selected_categorical,
        test_size=test_size,
        random_state=random_state,
        scale_numeric=scale_numeric,
        save_processed=save_artifacts,
    )

    X_train: pd.DataFrame = prep["X_train"]
    X_test: pd.DataFrame = prep["X_test"]
    y_train: pd.Series = prep["y_train"]
    y_test: pd.Series = prep["y_test"]
    feature_names: list[str] = prep["feature_names"]

    monotone = build_monotone_constraints(feature_names, enabled=use_monotone_constraints)

    base_params: dict[str, Any] = {
        "n_estimators": 320,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "reg:squarederror",
        "random_state": random_state,
        "n_jobs": -1,
        "monotone_constraints": monotone,
    }
    if custom_params:
        base_params.update(custom_params)
        base_params["monotone_constraints"] = monotone

    tuning_results: list[dict[str, Any]] = []
    best_params = dict(base_params)

    effective_cv = min(cv_folds, max(2, len(X_train) // 5))

    if use_tuning and len(X_train) >= 25:
        param_dist = {
            "n_estimators": [180, 260, 340, 450],
            "max_depth": [3, 4, 5, 6, 7],
            "learning_rate": [0.03, 0.05, 0.08, 0.12],
            "subsample": [0.75, 0.85, 0.95],
            "colsample_bytree": [0.75, 0.85, 1.0],
            "min_child_weight": [1, 2, 3, 5],
            "reg_alpha": [0.0, 0.05, 0.1, 0.5],
            "reg_lambda": [0.5, 1.0, 2.0, 5.0],
        }
        estimator = xgb.XGBRegressor(
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1,
            monotone_constraints=monotone,
        )
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_dist,
            n_iter=min(n_iter, 40),
            scoring="neg_root_mean_squared_error",
            cv=effective_cv,
            random_state=random_state,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        model: xgb.XGBRegressor = search.best_estimator_
        best_params.update(search.best_params_)

        cv_res = pd.DataFrame(search.cv_results_)
        for _, r in cv_res.sort_values("rank_test_score").head(10).iterrows():
            tuning_results.append(
                {
                    "rank": int(r["rank_test_score"]),
                    "cv_rmse": round(float(-r["mean_test_score"]), 3),
                    "params": {k.replace("param_", ""): r[k] for k in cv_res.columns if k.startswith("param_")},
                }
            )
    else:
        model = xgb.XGBRegressor(**base_params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Cross-validation R^2 on training data
    if len(X_train) >= 15:
        cv_scores = cross_val_score(
            xgb.XGBRegressor(**best_params),
            X_train,
            y_train,
            cv=effective_cv,
            scoring="r2",
            n_jobs=-1,
        )
        cv_r2_mean = float(np.mean(cv_scores))
        cv_r2_std = float(np.std(cv_scores))
    else:
        cv_r2_mean = 0.0
        cv_r2_std = 0.0

    y_pred = np.maximum(model.predict(X_test), 0.0)
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))
    mape = float(np.mean(np.abs((y_test.values - y_pred) / np.maximum(y_test.values, 1.0))) * 100.0)

    metrics = {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
        "cv_r2_mean": round(cv_r2_mean, 4),
        "cv_r2_std": round(cv_r2_std, 4),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    eval_df = prep["X_test_raw"][["product_category", "seasonal_info", "current_price", "competitor_price"]].copy()
    eval_df["actual_demand"] = y_test.values
    eval_df["predicted_demand"] = np.round(y_pred, 2)
    eval_df["residual"] = np.round(eval_df["actual_demand"] - eval_df["predicted_demand"], 2)
    eval_df["abs_error"] = np.abs(eval_df["residual"])

    importance_df = _extract_feature_importance(model, feature_names)
    shap_df, shap_err = compute_shap_summary(model, X_test)

    serializable_params = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in best_params.items()
    }
    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if save_artifacts:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save_model(str(config.MODEL_PATH))

        artifacts = {
            "transformer": prep["transformer"],
            "feature_names": feature_names,
            "numeric_features": prep["numeric_features"],
            "categorical_features": prep["categorical_features"],
            "scale_numeric": scale_numeric,
            "use_monotone_constraints": use_monotone_constraints,
            "metrics": metrics,
            "params": serializable_params,
            "eval_df": eval_df,
            "feature_importance": importance_df,
            "shap_summary": shap_df,
            "shap_error": shap_err,
            "tuning_results": tuning_results,
            "trained_at": trained_at,
        }
        joblib.dump(artifacts, config.MODEL_ARTIFACTS_PATH)

        metadata = {
            "model_type": "XGBRegressor",
            "target": preprocessing.TARGET_COLUMN,
            "trained_at": trained_at,
            "is_tuned": bool(use_tuning),
            "use_monotone_constraints": bool(use_monotone_constraints),
            "metrics": metrics,
            "params": serializable_params,
            "feature_names": feature_names,
        }
        config.MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        database.log_model_run(
            {
                "model_name": "XGBoost Regressor (Tuned)" if use_tuning else "XGBoost Regressor",
                "dataset_rows": metrics["dataset_rows"],
                "train_rows": metrics["train_rows"],
                "test_rows": metrics["test_rows"],
                "mae": metrics["mae"],
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "cv_r2_mean": metrics["cv_r2_mean"],
                "params": {k: v for k, v in serializable_params.items() if k != "monotone_constraints"},
                "is_tuned": int(use_tuning),
            }
        )

    return {
        "model": model,
        "transformer": prep["transformer"],
        "feature_names": feature_names,
        "metrics": metrics,
        "params": serializable_params,
        "eval_df": eval_df,
        "feature_importance": importance_df,
        "shap_summary": shap_df,
        "shap_error": shap_err,
        "tuning_results": tuning_results,
        "trained_at": trained_at,
    }
