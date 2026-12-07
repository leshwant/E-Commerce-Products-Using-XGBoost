"""Page 3: Module 1 - Product Data Collection, Cleaning, Feature Engineering & Preparation."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src import data_collection, database, preprocessing, ui


ui.start_page(
    title="Module 1 · Data Collection & Preprocessing",
    subtitle="Ingest e-commerce CSV data or generate synthetic catalogs, audit quality, clean anomalies, and prepare ML features.",
    badge="Module 1 Pipeline",
    page_icon="🧹",
)

# Initialize session storage for active working dataset
if "m1_raw_df" not in st.session_state:
    if config.SAMPLE_DATA_PATH.exists():
        df_init, _ = data_collection.load_csv_dataset(config.SAMPLE_DATA_PATH)
        st.session_state["m1_raw_df"] = df_init
        st.session_state["m1_source_label"] = "Built-in Synthetic Sample (data/sample_products.csv)"
        st.session_state["m1_is_synthetic"] = True
    else:
        st.session_state["m1_raw_df"] = data_collection.generate_synthetic_dataset(600, 42, True)
        st.session_state["m1_source_label"] = "Generated Synthetic Dataset"
        st.session_state["m1_is_synthetic"] = True

# Step 1: Data Source Ingestion
ui.section_header("1.1 E-Commerce Data Collection & Source")

source_mode = st.radio(
    "Choose Dataset Source",
    [
        "Built-in Synthetic Sample Dataset (sample_products.csv)",
        "Generate Custom Synthetic Dataset",
        "Upload Custom CSV Dataset",
    ],
    horizontal=True,
)

if source_mode == "Built-in Synthetic Sample Dataset (sample_products.csv)":
    c1, c2 = st.columns([3, 1])
    with c1:
        st.info(
            "Uses `data/sample_products.csv` containing realistic synthetic e-commerce records "
            "including intentional missing values, duplicates, invalid rows, and outliers to demonstrate cleaning."
        )
    with c2:
        if st.button("Reload Sample Data", type="primary", use_container_width=True):
            df_loaded, missing_cols = data_collection.load_csv_dataset(config.SAMPLE_DATA_PATH)
            st.session_state["m1_raw_df"] = df_loaded
            st.session_state["m1_source_label"] = "Built-in Synthetic Sample (data/sample_products.csv)"
            st.session_state["m1_is_synthetic"] = True
            st.session_state.pop("m1_cleaned_df", None)
            st.success(f"Loaded {len(df_loaded)} rows from sample_products.csv.")

elif source_mode == "Generate Custom Synthetic Dataset":
    g1, g2, g3, g4 = st.columns([1.2, 1, 1.4, 1])
    with g1:
        n_rows = st.slider("Number of Product Records", 150, 1500, 600, 50)
    with g2:
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42)
    with g3:
        inject_issues = st.checkbox("Inject Realistic Data Quality Issues", value=True)
    with g4:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("Generate Synthetic Data", type="primary", use_container_width=True):
            gen_df = data_collection.save_sample_dataset(
                n_rows=n_rows,
                seed=int(seed),
                include_quality_issues=inject_issues,
            )
            st.session_state["m1_raw_df"] = gen_df
            st.session_state["m1_source_label"] = f"Synthetic E-Commerce Generator ({len(gen_df)} rows, seed={seed})"
            st.session_state["m1_is_synthetic"] = True
            st.session_state.pop("m1_cleaned_df", None)
            st.success(f"Generated {len(gen_df)} synthetic product records and updated sample_products.csv.")

else:
    uploaded = st.file_uploader(
        "Upload E-Commerce CSV (Requires 13 standard columns or standard aliases)",
        type=["csv"],
    )
    with st.expander("Expected CSV Columns Reference"):
        st.write(pd.DataFrame({"Canonical Column": config.REQUIRED_COLUMNS, "Display Name": [config.COLUMN_DISPLAY_NAMES[c] for c in config.REQUIRED_COLUMNS]}))

    if uploaded is not None:
        try:
            up_df, missing_cols = data_collection.load_csv_dataset(uploaded)
            if missing_cols:
                st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
            else:
                st.session_state["m1_raw_df"] = up_df
                st.session_state["m1_source_label"] = f"Uploaded CSV: {uploaded.name}"
                st.session_state["m1_is_synthetic"] = False
                st.session_state.pop("m1_cleaned_df", None)
                st.success(f"Successfully loaded {len(up_df)} rows from '{uploaded.name}'.")
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV: {exc}")

raw_df: pd.DataFrame = st.session_state["m1_raw_df"]
if st.session_state.get("m1_is_synthetic", True):
    ui.render_synthetic_disclosure()

stats = data_collection.compute_dataset_statistics(raw_df)

# Step 2: Raw Dataset Statistics & Preview
s1, s2, s3, s4 = st.columns(4)
with s1:
    ui.render_kpi_card("Raw Rows", f"{stats['rows']:,}", st.session_state.get("m1_source_label", "")[:34], "neutral", "blue")
with s2:
    ui.render_kpi_card("Schema Columns", f"{stats['columns']}", "13 required fields validated", "neutral", "cyan")
with s3:
    miss_tone = "negative" if stats["total_missing_cells"] > 0 else "positive"
    ui.render_kpi_card("Missing Cells", f"{stats['total_missing_cells']:,}", f"{len(stats['missing_by_column'])} affected columns", miss_tone, "amber")
with s4:
    dup_tone = "negative" if stats["duplicate_rows"] > 0 else "positive"
    ui.render_kpi_card("Exact Duplicates", f"{stats['duplicate_rows']:,}", "Detected prior to cleaning", dup_tone, "emerald")

st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

prev_tab, stat_tab, dist_tab = st.tabs(["Raw Dataset Preview", "Summary Statistics", "Category & Missing Diagnostics"])
with prev_tab:
    st.dataframe(raw_df.head(50), use_container_width=True, height=300, hide_index=True)
with stat_tab:
    st.dataframe(stats["numeric_summary"], use_container_width=True)
with dist_tab:
    dc1, dc2 = st.columns(2)
    with dc1:
        cat_df = pd.DataFrame(list(stats["category_counts"].items()), columns=["Category", "Count"])
        fig_cat = px.bar(cat_df, x="Category", y="Count", color_discrete_sequence=[ui.PLOTLY_COLORS["navy"]])
        ui.style_plotly_chart(fig_cat, title="Records by Product Category", height=320)
        st.plotly_chart(fig_cat, use_container_width=True)
    with dc2:
        if stats["missing_by_column"]:
            miss_df = pd.DataFrame(list(stats["missing_by_column"].items()), columns=["Column", "Missing Count"])
            fig_miss = px.bar(miss_df, x="Column", y="Missing Count", color_discrete_sequence=[ui.PLOTLY_COLORS["amber"]])
            ui.style_plotly_chart(fig_miss, title="Missing Values by Column", height=320)
            st.plotly_chart(fig_miss, use_container_width=True)
        else:
            st.success("Zero missing cells detected in the raw dataset.")

# Step 3: Data Cleaning (1.2)
ui.section_header("1.2 Data Cleaning & Quality Enforcement")
cl1, cl2, cl3 = st.columns([1.6, 1.2, 1.4])
with cl1:
    outlier_method = st.selectbox(
        "Outlier Treatment Strategy",
        ["IQR (Winsorize)", "Z-Score (Cap)", "IQR (Remove)", "None"],
        index=0,
    )
with cl2:
    iqr_mult = st.slider("IQR Fence Multiplier", 1.5, 4.0, 2.5, 0.25)
with cl3:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    run_clean = st.button("Run Cleaning Pipeline", type="primary", use_container_width=True)

if run_clean:
    cleaned_df, clean_report = preprocessing.clean_ecommerce_data(
        raw_df,
        outlier_method=outlier_method,
        iqr_multiplier=iqr_mult,
    )
    st.session_state["m1_cleaned_df"] = cleaned_df
    st.session_state["m1_clean_report"] = clean_report
    st.success(f"Data cleaning finished: {clean_report['final_rows']} verified clean rows ready for preprocessing.")

if "m1_clean_report" in st.session_state:
    rep = st.session_state["m1_clean_report"]
    r1, r2, r3, r4, r5 = st.columns(5)
    with r1:
        ui.render_kpi_card("Clean Rows", f"{rep['final_rows']:,}", f"{rep['final_rows'] - rep['initial_rows']:+d} net", "positive", "emerald")
    with r2:
        ui.render_kpi_card("Missing Imputed", f"{rep['missing_cells_initial']}", f"{rep['remaining_missing_cells']} left", "neutral", "blue")
    with r3:
        ui.render_kpi_card("Duplicates", f"{rep['duplicates_removed']}", "Removed", "neutral", "cyan")
    with r4:
        ui.render_kpi_card("Invalid Fixed", f"{rep['invalid_records_detected']}", "Validated", "neutral", "amber")
    with r5:
        ui.render_kpi_card("Outliers Handled", f"{rep['outliers_detected']}", f"{rep['consistency_fixes']} consistency", "neutral", "blue")

    with st.expander("Detailed Cleaning Audit Breakdown"):
        st.json(rep)

# Step 4: Preprocessing & Feature Engineering (1.3 & 1.4)
ui.section_header("1.3 & 1.4 Feature Engineering, Encoding, Scaling & Export")

cleaned_active = st.session_state.get("m1_cleaned_df")
if cleaned_active is None:
    st.info("Click **Run Cleaning Pipeline** above to unlock preprocessing, feature engineering, and dataset export.")
else:
    p1, p2, p3 = st.columns([1.6, 1.2, 1.0])
    with p1:
        selected_num = st.multiselect(
            "Numeric & Engineered Features",
            preprocessing.ALL_NUMERIC_FEATURES,
            default=preprocessing.ALL_NUMERIC_FEATURES,
        )
    with p2:
        selected_cat = st.multiselect(
            "Categorical Features (One-Hot Encoded)",
            preprocessing.ALL_CATEGORICAL_FEATURES,
            default=preprocessing.ALL_CATEGORICAL_FEATURES,
        )
    with p3:
        scale_num = st.checkbox("Scale Numeric Features (StandardScaler)", value=True)
        test_split = st.slider("Test Split Ratio", 0.10, 0.35, 0.20, 0.05)

    act_p1, act_p2, act_p3 = st.columns(3)
    with act_p1:
        if st.button("Prepare & Save Data", type="primary", use_container_width=True):
            if not selected_num:
                st.error("Select at least one numeric feature.")
            else:
                prep_out = preprocessing.prepare_training_data(
                    cleaned_df=cleaned_active,
                    selected_numeric=selected_num,
                    selected_categorical=selected_cat,
                    test_size=test_split,
                    scale_numeric=scale_num,
                    save_processed=True,
                )
                st.session_state["m1_prep_summary"] = {
                    "total_rows": len(prep_out["featured_df"]),
                    "train_shape": prep_out["X_train"].shape,
                    "test_shape": prep_out["X_test"].shape,
                    "feature_count": len(prep_out["feature_names"]),
                    "feature_names": prep_out["feature_names"],
                }
                st.success(
                    f"Saved `data/processed_data.csv` ({len(prep_out['featured_df'])} rows, "
                    f"{len(prep_out['feature_names'])} transformed ML features)."
                )
    with act_p2:
        st.download_button(
            "Download Clean CSV",
            data=cleaned_active.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_ecommerce_products.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with act_p3:
        if st.button("Sync 48 SKUs to SQLite", use_container_width=True):
            is_synth = 1 if st.session_state.get("m1_is_synthetic", True) else 0
            count = database.upsert_products_df(
                cleaned_active[config.REQUIRED_COLUMNS].head(48),
                replace_all=True,
                is_synthetic=is_synth,
            )
            st.success(f"Synced {count} cleaned products into SQLite catalog (`ecommerce.db`).")

    if "m1_prep_summary" in st.session_state:
        ps = st.session_state["m1_prep_summary"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Training Matrix Shape", f"{ps['train_shape'][0]} × {ps['train_shape'][1]}")
        m2.metric("Test Matrix Shape", f"{ps['test_shape'][0]} × {ps['test_shape'][1]}")
        m3.metric("Engineered + Encoded Features", f"{ps['feature_count']}")
        st.write("Preview of Engineered Features (`processed_data.csv`):")
        if config.PROCESSED_DATA_PATH.exists():
            proc_preview = pd.read_csv(config.PROCESSED_DATA_PATH)
            st.dataframe(proc_preview.head(20), use_container_width=True, height=260, hide_index=True)
