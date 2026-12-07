"""Page 10: XGBoost Model Performance, Residual Diagnostics & SHAP Explainability."""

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
from src import database, ui


ui.start_page(
    title="XGBoost Model Performance & Explainable AI",
    subtitle="Evaluate regression accuracy (MAE, MSE, RMSE, R²), residual diagnostics, category errors, SHAP attributions, and retraining runs.",
    badge="ML Diagnostics",
    page_icon="📈",
)

model, artifacts = ui.get_active_pipeline()
meta = ui.get_model_metadata()
metrics = artifacts.get("metrics", {})
eval_df: pd.DataFrame = artifacts.get("eval_df", pd.DataFrame())
imp_df: pd.DataFrame = artifacts.get("feature_importance", pd.DataFrame())
shap_df = artifacts.get("shap_summary")
runs_df = database.get_model_runs(limit=50)

# Metric Strip
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    ui.render_kpi_card("Model R²", f"{metrics.get('r2', 0):.4f}", f"CV R²: {metrics.get('cv_r2_mean', 0):.4f}", "positive", "emerald")
with m2:
    ui.render_kpi_card("MAE", f"{metrics.get('mae', 0):.2f}", "Mean Abs Error (units)", "neutral", "blue")
with m3:
    ui.render_kpi_card("MSE", f"{metrics.get('mse', 0):.2f}", "Mean Squared Error", "neutral", "cyan")
with m4:
    ui.render_kpi_card("RMSE", f"{metrics.get('rmse', 0):.2f}", f"MAPE: {metrics.get('mape_pct', 0):.1f}%", "neutral", "amber")
with m5:
    ui.render_kpi_card("Dataset Rows", f"{metrics.get('dataset_rows', 0):,}", f"Test: {metrics.get('test_rows', 0)} rows", "neutral", "blue")

st.caption(
    f"Active model file: `models/xgboost_model.json` | Last trained: **{artifacts.get('trained_at', 'N/A')}** | "
    f"Economic Monotonic Constraints: **{'Enabled' if artifacts.get('use_monotone_constraints', True) else 'Disabled'}**"
)

if not eval_df.empty:
    c1, c2 = st.columns(2)
    with c1:
        fig_avp = px.scatter(
            eval_df,
            x="actual_demand",
            y="predicted_demand",
            color="product_category",
            hover_data=["seasonal_info", "residual"],
            color_discrete_sequence=["#0B1528", "#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#6366F1"],
        )
        max_val = float(max(eval_df["actual_demand"].max(), eval_df["predicted_demand"].max())) * 1.05
        fig_avp.add_trace(
            go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode="lines",
                name="Ideal y = x",
                line=dict(color="#EF4444", width=2, dash="dash"),
            )
        )
        ui.style_plotly_chart(
            fig_avp,
            title="Actual vs Predicted Demand (Test Set)",
            height=400,
            xaxis_title="Actual Demand (Units)",
            yaxis_title="Predicted Demand (Units)",
        )
        st.plotly_chart(fig_avp, use_container_width=True)

    with c2:
        fig_res = px.histogram(
            eval_df,
            x="residual",
            nbins=28,
            color_discrete_sequence=[ui.PLOTLY_COLORS["navy"]],
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="#EF4444")
        ui.style_plotly_chart(
            fig_res,
            title="Residual Error Distribution",
            height=400,
            xaxis_title="Residual Error (Units)",
            yaxis_title="Count",
        )
        st.plotly_chart(fig_res, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        cat_err = (
            eval_df.groupby("product_category", as_index=False)
            .agg(
                samples=("actual_demand", "count"),
                mae=("abs_error", "mean"),
                rmse=("residual", lambda s: float(np.sqrt(np.mean(s ** 2)))),
            )
            .round(2)
        )
        fig_cerr = go.Figure()
        fig_cerr.add_trace(go.Bar(name="MAE", x=cat_err["product_category"], y=cat_err["mae"], marker_color=ui.PLOTLY_COLORS["blue"]))
        fig_cerr.add_trace(go.Bar(name="RMSE", x=cat_err["product_category"], y=cat_err["rmse"], marker_color=ui.PLOTLY_COLORS["amber"]))
        fig_cerr.update_layout(barmode="group")
        ui.style_plotly_chart(
            fig_cerr,
            title="Error by Category (MAE vs RMSE)",
            height=390,
            xaxis_title="Category",
            yaxis_title="Error (Units)",
        )
        st.plotly_chart(fig_cerr, use_container_width=True)

    with c4:
        imp_metric = st.selectbox("Feature Importance Metric", ["importance", "gain", "weight", "cover"], index=0)
        if not imp_df.empty:
            top_imp = imp_df.sort_values(imp_metric, ascending=False).head(12).sort_values(imp_metric, ascending=True)
            fig_imp = go.Figure(
                go.Bar(
                    x=top_imp[imp_metric],
                    y=top_imp["feature"],
                    orientation="h",
                    marker_color=ui.PLOTLY_COLORS["navy"],
                )
            )
            ui.style_plotly_chart(
                fig_imp,
                title=f"Top 12 Features by XGBoost '{imp_metric}'",
                height=340,
                xaxis_title=imp_metric.title(),
                yaxis_title="",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

if shap_df is not None and not shap_df.empty:
    top_shap = shap_df.head(14).sort_values("mean_abs_shap", ascending=True)
    fig_shap = go.Figure(
        go.Bar(
            x=top_shap["mean_abs_shap"],
            y=top_shap["feature"],
            orientation="h",
            marker_color=ui.PLOTLY_COLORS["cyan"],
        )
    )
    ui.style_plotly_chart(
        fig_shap,
        title="Explainable AI: Global SHAP Attribution",
        height=400,
        xaxis_title="Mean |SHAP Value| (Units)",
        yaxis_title="",
    )
    st.plotly_chart(fig_shap, use_container_width=True)

if not runs_df.empty:
    st.subheader("Model Training & Feedback Retraining History")
    if len(runs_df) > 1:
        chrono_runs = runs_df.sort_values("id", ascending=True)
        fig_runs = go.Figure()
        fig_runs.add_trace(
            go.Scatter(
                x=chrono_runs["id"],
                y=chrono_runs["r2"],
                mode="lines+markers",
                name="Test R²",
                line=dict(color=ui.PLOTLY_COLORS["emerald"], width=3),
            )
        )
        ui.style_plotly_chart(
            fig_runs,
            title="Model R² Progression Across Training Runs",
            height=300,
            xaxis_title="Run ID",
            yaxis_title="R² Score",
        )
        st.plotly_chart(fig_runs, use_container_width=True)
    st.dataframe(runs_df, use_container_width=True, hide_index=True)

with st.expander("Active XGBoost Hyperparameters & Metadata JSON"):
    st.json(meta or artifacts.get("params", {}))
