"""Page 4: Module 2 - XGBoost Demand Model Training, Tuning & Validation."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import data_collection, database, preprocessing, train_model, ui


ui.start_page(
    title="Module 2 · XGBoost Demand Model Training",
    subtitle="Train and tune an XGBoost Regressor to forecast product demand before price optimization.",
    badge="XGBoost ML Pipeline",
    page_icon="🧠",
)

if config.PROCESSED_DATA_PATH.exists():
    train_source_df = pd.read_csv(config.PROCESSED_DATA_PATH)
    source_note = "Active dataset: `data/processed_data.csv` (cleaned & feature-engineered)"
else:
    raw_df, _ = data_collection.load_csv_dataset(config.SAMPLE_DATA_PATH)
    train_source_df, _ = preprocessing.clean_ecommerce_data(raw_df)
    source_note = "Fallback cleaned dataset from `data/sample_products.csv`"

settings = database.get_settings()

# Dataset summary strip
d1, d2, d3, d4 = st.columns(4)
with d1:
    ui.render_kpi_card("Training Pool Size", f"{len(train_source_df):,}", "Cleaned SKU records", "neutral", "blue")
with d2:
    ui.render_kpi_card("Target Metric", "Demand", "Unit demand regression", "neutral", "cyan")
with d3:
    ui.render_kpi_card("Categories", f"{train_source_df['product_category'].nunique()}", "One-Hot encoded", "neutral", "emerald")
with d4:
    ui.render_kpi_card("Avg Observed Demand", f"{train_source_df['product_demand'].mean():.1f}", "Units per period", "neutral", "amber")

st.caption(source_note)

ui.section_header("2.1 & 2.2 Model Configuration & Hyperparameter Optimization")

mode = st.radio(
    "Training Mode",
    ["Manual Hyperparameters (Fast)", "Automated Hyperparameter Tuning (RandomizedSearchCV + CV)"],
    horizontal=True,
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    test_size = st.slider("Test Split (%)", 10, 35, 20, 5) / 100.0
    use_monotone = st.checkbox(
        "Economic Monotonic Constraints",
        value=bool(settings.get("use_monotone_constraints", True)),
        help="Enforces non-increasing demand when price rises and non-decreasing demand with higher ratings/discounts.",
    )
with c2:
    scale_numeric = st.checkbox("Apply StandardScaler", value=True)
    cv_folds = st.slider("Cross-Validation Folds", 3, 7, 5)

if mode == "Manual Hyperparameters (Fast)":
    with c3:
        n_estimators = st.slider("n_estimators", 100, 600, 320, 20)
        max_depth = st.slider("max_depth", 2, 10, 5)
        learning_rate = st.select_slider("learning_rate", options=[0.02, 0.03, 0.05, 0.08, 0.10, 0.15], value=0.05)
    with c4:
        subsample = st.slider("subsample", 0.6, 1.0, 0.85, 0.05)
        colsample = st.slider("colsample_bytree", 0.6, 1.0, 0.85, 0.05)
        reg_lambda = st.select_slider("reg_lambda (L2)", options=[0.1, 0.5, 1.0, 2.0, 5.0], value=1.0)
    n_iter = 16
    custom_params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample,
        "reg_lambda": reg_lambda,
    }
    use_tuning = False
else:
    with c3:
        n_iter = st.slider("Random Search Iterations", 8, 30, 14, 2)
    with c4:
        st.info("Searches across `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, and L1/L2 regularization.")
    custom_params = None
    use_tuning = True

if st.button("Train & Save XGBoost Model", type="primary"):
    with st.spinner("Training XGBoost demand regression pipeline & computing SHAP explanations..."):
        result = train_model.train_xgboost_model(
            df=train_source_df,
            test_size=test_size,
            scale_numeric=scale_numeric,
            use_monotone_constraints=use_monotone,
            use_tuning=use_tuning,
            n_iter=n_iter,
            cv_folds=cv_folds,
            custom_params=custom_params,
            save_artifacts=True,
        )
        st.session_state["last_train_result"] = result
        database.save_settings({"use_monotone_constraints": use_monotone})
        st.cache_resource.clear()
        st.success(
            f"Model trained and saved to `models/xgboost_model.json`! "
            f"Test R² = {result['metrics']['r2']:.4f} | RMSE = {result['metrics']['rmse']:.2f}"
        )

# Display latest trained model evaluation (either from current session or loaded artifacts)
_, active_artifacts = ui.get_active_pipeline()
active_result = st.session_state.get("last_train_result") or active_artifacts

if active_result:
    metrics = active_result["metrics"]
    eval_df = active_result["eval_df"]
    imp_df = active_result["feature_importance"]
    shap_df = active_result.get("shap_summary")
    tuning_res = active_result.get("tuning_results", [])

    st.markdown("### 2.3 & 2.4 Model Evaluation & Diagnostics")
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        ui.render_kpi_card("R² Score", f"{metrics['r2']:.4f}", f"CV R²: {metrics.get('cv_r2_mean', 0):.4f}", "positive", "emerald")
    with m2:
        ui.render_kpi_card("MAE", f"{metrics['mae']:.2f}", "Mean Absolute Error (units)", "neutral", "blue")
    with m3:
        ui.render_kpi_card("MSE", f"{metrics['mse']:.2f}", "Mean Squared Error", "neutral", "cyan")
    with m4:
        ui.render_kpi_card("RMSE", f"{metrics['rmse']:.2f}", f"MAPE: {metrics.get('mape_pct', 0):.1f}%", "neutral", "amber")
    with m5:
        ui.render_kpi_card("Train / Test Split", f"{metrics['train_rows']} / {metrics['test_rows']}", f"Total {metrics['dataset_rows']} rows", "neutral", "blue")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        fig_scatter = px.scatter(
            eval_df,
            x="actual_demand",
            y="predicted_demand",
            color="product_category",
            hover_data=["seasonal_info", "current_price", "competitor_price"],
            color_discrete_sequence=["#0B1528", "#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#6366F1"],
        )
        max_axis = float(max(eval_df["actual_demand"].max(), eval_df["predicted_demand"].max())) * 1.05
        fig_scatter.add_trace(
            go.Scatter(
                x=[0, max_axis],
                y=[0, max_axis],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#EF4444", dash="dash", width=2),
            )
        )
        ui.style_plotly_chart(
            fig_scatter,
            title="Actual vs Predicted Demand (Test Set)",
            height=410,
            xaxis_title="Actual Demand (Units)",
            yaxis_title="Predicted Demand (Units)",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with g2:
        top_imp = imp_df.head(14).sort_values("importance", ascending=True)
        fig_imp = go.Figure(
            go.Bar(
                x=top_imp["importance"],
                y=top_imp["feature"],
                orientation="h",
                marker_color=ui.PLOTLY_COLORS["blue"],
            )
        )
        ui.style_plotly_chart(
            fig_imp,
            title="Top 14 Feature Importances",
            height=410,
            xaxis_title="Relative Split Importance",
            yaxis_title="",
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    if shap_df is not None and not shap_df.empty:
        top_shap = shap_df.head(12).sort_values("mean_abs_shap", ascending=True)
        fig_shap = go.Figure(
            go.Bar(
                x=top_shap["mean_abs_shap"],
                y=top_shap["feature"],
                orientation="h",
                marker_color=ui.PLOTLY_COLORS["navy"],
            )
        )
        ui.style_plotly_chart(
            fig_shap,
            title="Global SHAP Impact (Mean |SHAP|)",
            height=380,
            xaxis_title="Mean |SHAP| Impact (Units)",
            yaxis_title="",
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    if tuning_res:
        st.subheader("Hyperparameter Tuning Leaderboard")
        tune_rows = [
            {"Rank": r["rank"], "CV RMSE": r["cv_rmse"], **r["params"]}
            for r in tuning_res
        ]
        st.dataframe(pd.DataFrame(tune_rows), use_container_width=True, hide_index=True)
