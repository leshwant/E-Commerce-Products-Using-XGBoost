"""Page 11: Administrator Pricing Guardrails, Model Policies & System Maintenance."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

import config
from src import bootstrap, data_collection, database, preprocessing, train_model, ui


ui.start_page(
    title="Platform Settings & Business Guardrails",
    subtitle="Configure minimum profit margins, price corridors, strategy parameters, and database/model lifecycle controls.",
    badge="Admin Controls",
    page_icon="⚙️",
)

settings = database.get_settings()

ui.section_header("Pricing Guardrails & Strategy Configuration")
with st.form("settings_form"):
    s1, s2, s3 = st.columns(3)
    with s1:
        min_margin = st.number_input(
            "Minimum Profit Margin (%)",
            min_value=0.0,
            max_value=80.0,
            value=float(settings.get("min_profit_margin_pct", 15.0)),
            step=1.0,
            help="Hard guardrail: AI will never recommend a price yielding margin below this percentage.",
        )
        global_min = st.number_input(
            "Global Minimum Selling Price ($)",
            min_value=0.5,
            max_value=1000.0,
            value=float(settings.get("global_min_price", 5.0)),
            step=1.0,
        )
        global_max = st.number_input(
            "Global Maximum Selling Price ($)",
            min_value=10.0,
            max_value=50000.0,
            value=float(settings.get("global_max_price", 5000.0)),
            step=50.0,
        )
    with s2:
        max_change = st.number_input(
            "Max Single-Step Price Change (%)",
            min_value=5.0,
            max_value=90.0,
            value=float(settings.get("max_price_change_pct", 35.0)),
            step=5.0,
        )
        def_idx = (
            config.PRICING_STRATEGIES.index(settings.get("default_strategy", "Profit Maximization"))
            if settings.get("default_strategy") in config.PRICING_STRATEGIES
            else 0
        )
        def_strategy = st.selectbox("Default Pricing Strategy", config.PRICING_STRATEGIES, index=def_idx)
        comp_undercut = st.number_input(
            "Competitive Undercut Target (%)",
            min_value=0.0,
            max_value=20.0,
            value=float(settings.get("competitive_undercut_pct", 2.5)),
            step=0.5,
        )
    with s3:
        surge_thresh = st.number_input(
            "Demand Surge Ratio Threshold",
            min_value=1.0,
            max_value=3.0,
            value=float(settings.get("demand_surge_threshold", 1.20)),
            step=0.05,
        )
        soft_thresh = st.number_input(
            "Soft Demand Ratio Threshold",
            min_value=0.2,
            max_value=1.0,
            value=float(settings.get("demand_soft_threshold", 0.85)),
            step=0.05,
        )
        grid_steps = st.slider(
            "Optimization Price Grid Steps",
            min_value=30,
            max_value=150,
            value=int(settings.get("price_grid_steps", 80)),
            step=10,
        )

    c1, c2 = st.columns(2)
    with c1:
        monotone = st.checkbox(
            "Enable Monotonic Constraints",
            value=bool(settings.get("use_monotone_constraints", True)),
        )
    with c2:
        curr_choices = ["$", "€", "£", "₹"]
        c_idx = curr_choices.index(settings.get("currency_symbol", "$")) if settings.get("currency_symbol") in curr_choices else 0
        currency = st.selectbox("Display Currency Symbol", curr_choices, index=c_idx)

    b1, b2 = st.columns(2)
    with b1:
        save_btn = st.form_submit_button("Save Guardrail Settings", type="primary", use_container_width=True)
    with b2:
        reset_btn = st.form_submit_button("Restore Factory Defaults", use_container_width=True)

if save_btn:
    if global_min >= global_max:
        st.error("Global Minimum Price must be strictly less than Global Maximum Price.")
    else:
        database.save_settings(
            {
                "min_profit_margin_pct": min_margin,
                "global_min_price": global_min,
                "global_max_price": global_max,
                "max_price_change_pct": max_change,
                "default_strategy": def_strategy,
                "competitive_undercut_pct": comp_undercut,
                "demand_surge_threshold": surge_thresh,
                "demand_soft_threshold": soft_thresh,
                "use_monotone_constraints": monotone,
                "price_grid_steps": grid_steps,
                "currency_symbol": currency,
            }
        )
        st.success("Guardrails and platform settings saved to SQLite.")
        st.rerun()

if reset_btn:
    database.reset_settings()
    st.success("Settings restored to defaults.")
    st.rerun()

# System Health Diagnostics
ui.section_header("System Artifacts & Storage Health")
health_rows = []
for label, path in [
    ("Synthetic Sample Dataset", config.SAMPLE_DATA_PATH),
    ("Processed Training Dataset", config.PROCESSED_DATA_PATH),
    ("XGBoost Model JSON", config.MODEL_PATH),
    ("Preprocessor & Artifacts", config.MODEL_ARTIFACTS_PATH),
    ("SQLite Database", config.DB_PATH),
    ("Brand Logo PNG", config.LOGO_PATH),
]:
    exists = path.exists()
    size_kb = round(path.stat().st_size / 1024.0, 2) if exists else 0.0
    health_rows.append(
        {
            "Component": label,
            "Relative Path": str(path.relative_to(config.BASE_DIR)),
            "Status": "Ready" if exists else "Missing",
            "Size (KB)": size_kb,
        }
    )
st.dataframe(pd.DataFrame(health_rows), use_container_width=True, hide_index=True)

m1, m2 = st.columns(2)
with m1:
    if st.button("Rebuild Sample Data & Retrain Model", use_container_width=True):
        with st.spinner("Regenerating synthetic dataset, cleaning, reseeding SQLite, and retraining XGBoost..."):
            raw = data_collection.save_sample_dataset(n_rows=600, seed=42, include_quality_issues=True)
            cleaned, _ = preprocessing.clean_ecommerce_data(raw)
            featured = preprocessing.engineer_features(cleaned)
            featured.to_csv(config.PROCESSED_DATA_PATH, index=False)
            database.upsert_products_df(cleaned[config.REQUIRED_COLUMNS].head(48), replace_all=True, is_synthetic=1)
            train_model.train_xgboost_model(cleaned, use_monotone_constraints=monotone, save_artifacts=True)
            st.cache_resource.clear()
            st.success("System data, catalog, and XGBoost model cleanly rebuilt!")
            st.rerun()

with m2:
    confirm_clear = st.checkbox("Confirm clearing audit logs")
    if st.button("Clear Prediction & Audit History", disabled=not confirm_clear, use_container_width=True):
        database.clear_prediction_history()
        st.success("Prediction history and price audit tables cleared.")
        st.rerun()
