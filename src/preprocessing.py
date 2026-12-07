"""Module 1.2 & 1.3: Data cleaning, outlier handling, feature engineering, encoding, scaling, and splitting."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


ENGINEERED_FEATURES = [
    "price_to_competitor_ratio",
    "price_gap",
    "price_gap_pct",
    "margin_per_unit",
    "gross_margin_pct",
    "effective_price",
    "effective_price_to_comp",
    "stock_to_sales_ratio",
    "log_historical_sales",
    "log_historical_revenue",
    "rating_popularity_index",
    "season_demand_index",
]

BASE_NUMERIC_FEATURES = [
    "cost_price",
    "current_price",
    "competitor_price",
    "available_stock",
    "historical_sales",
    "customer_ratings",
    "discount_percentage",
    "historical_revenue",
]

ALL_NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_FEATURES
ALL_CATEGORICAL_FEATURES = ["product_category", "seasonal_info"]
TARGET_COLUMN = "product_demand"


def clean_ecommerce_data(
    df: pd.DataFrame,
    outlier_method: str = "IQR (Winsorize)",
    iqr_multiplier: float = 2.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Perform full Module 1.2 data cleaning:
    - Missing value detection & category-aware imputation
    - Exact & SKU duplicate record removal
    - Invalid value detection & remediation
    - Outlier identification & treatment (IQR Winsorization, Z-score Cap, or Remove)
    - Cross-column data consistency checking
    """
    work = df.copy()
    initial_rows = len(work)

    # Coerce numeric columns cleanly before diagnostics
    for col in config.NUMERIC_COLUMNS:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")

    for col in ["product_id", "product_name", "product_category", "seasonal_info"]:
        if col in work.columns:
            work[col] = work[col].astype("string").str.strip()
            work.loc[work[col].isin(["", "nan", "None", "<NA>"]), col] = pd.NA

    missing_cells_initial = int(work.isna().sum().sum())
    missing_breakdown = {
        str(col): int(cnt) for col, cnt in work.isna().sum().items() if cnt > 0
    }

    # 1. Remove exact duplicates and duplicate product_ids
    exact_dups = int(work.duplicated().sum())
    work = work.drop_duplicates().reset_index(drop=True)
    id_dups = int(work["product_id"].dropna().duplicated().sum()) if "product_id" in work.columns else 0
    if id_dups > 0:
        work = work.drop_duplicates(subset=["product_id"], keep="first").reset_index(drop=True)
    duplicates_removed = exact_dups + id_dups

    # Drop rows missing core identifiers or target
    essential_missing_before = len(work)
    work = work.dropna(subset=["product_id", "product_name"]).reset_index(drop=True)
    dropped_unrecoverable = essential_missing_before - len(work)

    # 2. Invalid value detection BEFORE imputation so invalid entries aren't masked
    invalid_counts = {
        "non_positive_cost": 0,
        "non_positive_price": 0,
        "non_positive_competitor": 0,
        "negative_stock": 0,
        "negative_sales_or_demand": 0,
        "out_of_range_ratings": 0,
        "out_of_range_discount": 0,
    }

    if "cost_price" in work.columns:
        mask = work["cost_price"] <= 0
        invalid_counts["non_positive_cost"] = int(mask.sum())
        work.loc[mask, "cost_price"] = np.nan

    if "current_price" in work.columns:
        mask = work["current_price"] <= 0
        invalid_counts["non_positive_price"] = int(mask.sum())
        work.loc[mask, "current_price"] = np.nan

    if "competitor_price" in work.columns:
        mask = work["competitor_price"] <= 0
        invalid_counts["non_positive_competitor"] = int(mask.sum())
        work.loc[mask, "competitor_price"] = np.nan

    if "available_stock" in work.columns:
        mask = work["available_stock"] < 0
        invalid_counts["negative_stock"] = int(mask.sum())
        work.loc[mask, "available_stock"] = np.nan

    for col in ["historical_sales", "product_demand", "historical_revenue"]:
        if col in work.columns:
            mask = work[col] < 0
            invalid_counts["negative_sales_or_demand"] += int(mask.sum())
            work.loc[mask, col] = np.nan

    if "customer_ratings" in work.columns:
        mask = (work["customer_ratings"] < 1.0) | (work["customer_ratings"] > 5.0)
        invalid_counts["out_of_range_ratings"] = int(mask.sum())
        work.loc[mask, "customer_ratings"] = np.nan

    if "discount_percentage" in work.columns:
        mask = (work["discount_percentage"] < 0.0) | (work["discount_percentage"] > 80.0)
        invalid_counts["out_of_range_discount"] = int(mask.sum())
        work.loc[mask, "discount_percentage"] = work.loc[mask, "discount_percentage"].clip(0.0, 50.0)

    total_invalid_detected = sum(invalid_counts.values())

    # 3. Missing-value imputation (categorical mode, numeric category median -> global median)
    if "product_category" in work.columns:
        cat_mode = work["product_category"].mode(dropna=True)
        fallback_cat = str(cat_mode.iloc[0]) if len(cat_mode) > 0 else config.CATEGORIES[0]
        work["product_category"] = work["product_category"].fillna(fallback_cat).astype(str)

    if "seasonal_info" in work.columns:
        season_mode = work["seasonal_info"].mode(dropna=True)
        fallback_season = str(season_mode.iloc[0]) if len(season_mode) > 0 else "Regular"
        work["seasonal_info"] = work["seasonal_info"].fillna(fallback_season).astype(str)
        work.loc[~work["seasonal_info"].isin(config.SEASONS), "seasonal_info"] = "Regular"

    for col in config.NUMERIC_COLUMNS:
        if col in work.columns and work[col].isna().any():
            if "product_category" in work.columns:
                cat_medians = work.groupby("product_category")[col].transform("median")
                work[col] = work[col].fillna(cat_medians)
            global_med = float(work[col].median()) if pd.notna(work[col].median()) else 0.0
            work[col] = work[col].fillna(global_med)

    # 4. Outlier identification & handling on key continuous metrics
    outlier_cols = ["current_price", "competitor_price", "product_demand", "historical_sales"]
    outliers_detected = 0
    outlier_details: dict[str, int] = {}

    if outlier_method != "None":
        drop_mask = pd.Series(False, index=work.index)
        for col in outlier_cols:
            if col not in work.columns or len(work) < 10:
                continue
            series = work[col].astype(float)
            if "Z-Score" in outlier_method:
                std = float(series.std())
                mean = float(series.mean())
                if std > 0:
                    low = max(0.01, mean - 3.5 * std)
                    high = mean + 3.5 * std
                else:
                    continue
            else:
                q1 = float(series.quantile(0.25))
                q3 = float(series.quantile(0.75))
                iqr = max(q3 - q1, 1e-6)
                low = max(0.01, q1 - iqr_multiplier * iqr)
                high = q3 + iqr_multiplier * iqr

            out_mask = (series < low) | (series > high)
            cnt = int(out_mask.sum())
            outlier_details[col] = cnt
            outliers_detected += cnt
            if "Remove" in outlier_method:
                drop_mask = drop_mask | out_mask
            else:
                work[col] = series.clip(lower=low, upper=high)

        if "Remove" in outlier_method and drop_mask.any():
            work = work.loc[~drop_mask].reset_index(drop=True)

    # 5. Data consistency checking & final type normalization
    consistency_fixes = 0
    if "current_price" in work.columns and "cost_price" in work.columns:
        # Fix severely inverted cost > 1.5 * current_price in corrupted records
        inv_mask = work["cost_price"] > work["current_price"] * 1.25
        if inv_mask.any():
            consistency_fixes += int(inv_mask.sum())
            work.loc[inv_mask, "cost_price"] = (work.loc[inv_mask, "current_price"] * 0.65).round(2)

    if "historical_revenue" in work.columns and "historical_sales" in work.columns:
        zero_rev_mask = (work["historical_revenue"] <= 0) & (work["historical_sales"] > 0)
        if zero_rev_mask.any():
            consistency_fixes += int(zero_rev_mask.sum())
            work.loc[zero_rev_mask, "historical_revenue"] = (
                work.loc[zero_rev_mask, "historical_sales"] * work.loc[zero_rev_mask, "current_price"]
            ).round(2)

    work["available_stock"] = work["available_stock"].round().astype(int)
    work["cost_price"] = work["cost_price"].round(2)
    work["current_price"] = work["current_price"].round(2)
    work["competitor_price"] = work["competitor_price"].round(2)
    work["product_demand"] = work["product_demand"].round(1)
    work["historical_sales"] = work["historical_sales"].round(1)
    work["customer_ratings"] = work["customer_ratings"].clip(1.0, 5.0).round(2)
    work["discount_percentage"] = work["discount_percentage"].clip(0.0, 80.0).round(1)
    work["historical_revenue"] = work["historical_revenue"].round(2)
    work["product_id"] = work["product_id"].astype(str)
    work["product_name"] = work["product_name"].astype(str)

    report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(work)),
        "missing_cells_initial": missing_cells_initial,
        "missing_breakdown": missing_breakdown,
        "duplicates_removed": int(duplicates_removed),
        "dropped_unrecoverable": int(dropped_unrecoverable),
        "invalid_records_detected": int(total_invalid_detected),
        "invalid_breakdown": invalid_counts,
        "outliers_detected": int(outliers_detected),
        "outlier_breakdown": outlier_details,
        "outlier_method": outlier_method,
        "consistency_fixes": int(consistency_fixes),
        "remaining_missing_cells": int(work.isna().sum().sum()),
    }
    return work, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-relevant price-elasticity, margin, inventory, and seasonal features.
    Used identically in training, evaluation, prediction, and price grid optimization.
    """
    feat = df.copy()

    comp = np.maximum(feat["competitor_price"].astype(float), 0.01)
    curr = np.maximum(feat["current_price"].astype(float), 0.01)
    cost = feat["cost_price"].astype(float)
    disc = feat["discount_percentage"].astype(float)
    sales = np.maximum(feat["historical_sales"].astype(float), 0.0)
    rev = np.maximum(feat["historical_revenue"].astype(float), 0.0)
    stock = np.maximum(feat["available_stock"].astype(float), 0.0)
    rating = feat["customer_ratings"].astype(float)

    feat["price_to_competitor_ratio"] = curr / comp
    feat["price_gap"] = curr - comp
    feat["price_gap_pct"] = (curr - comp) / comp
    feat["margin_per_unit"] = curr - cost
    feat["gross_margin_pct"] = (curr - cost) / curr
    feat["effective_price"] = curr * (1.0 - disc / 100.0)
    feat["effective_price_to_comp"] = feat["effective_price"] / comp
    feat["stock_to_sales_ratio"] = stock / (sales + 1.0)
    feat["log_historical_sales"] = np.log1p(sales)
    feat["log_historical_revenue"] = np.log1p(rev)
    feat["rating_popularity_index"] = rating * np.log1p(sales)
    feat["season_demand_index"] = (
        feat["seasonal_info"].astype(str).map(config.SEASON_MULTIPLIER_MAP).fillna(1.0)
    )
    return feat


def build_feature_transformer(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for scaling numeric features and encoding categoricals."""
    num_cols = numeric_features or list(ALL_NUMERIC_FEATURES)
    cat_cols = categorical_features or list(ALL_CATEGORICAL_FEATURES)

    num_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_training_data(
    cleaned_df: pd.DataFrame,
    selected_numeric: list[str] | None = None,
    selected_categorical: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_numeric: bool = True,
    save_processed: bool = True,
    processed_path: Path = config.PROCESSED_DATA_PATH,
) -> dict[str, Any]:
    """
    Execute full Module 1.3 preprocessing:
    feature engineering, feature selection, categorical encoding, scaling, and train/test split.
    """
    featured_df = engineer_features(cleaned_df)
    if save_processed:
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        featured_df.to_csv(processed_path, index=False)

    num_cols = selected_numeric or list(ALL_NUMERIC_FEATURES)
    cat_cols = selected_categorical or list(ALL_CATEGORICAL_FEATURES)
    feature_cols = num_cols + cat_cols

    X = featured_df[feature_cols].copy()
    y = featured_df[TARGET_COLUMN].astype(float).copy()

    stratify_col = None
    if "product_category" in featured_df.columns:
        counts = featured_df["product_category"].value_counts()
        if len(counts) > 1 and counts.min() >= 5 and len(featured_df) * test_size >= len(counts):
            stratify_col = featured_df["product_category"]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )

    transformer = build_feature_transformer(
        numeric_features=num_cols,
        categorical_features=cat_cols,
        scale_numeric=scale_numeric,
    )
    X_train_proc = transformer.fit_transform(X_train_raw)
    X_test_proc = transformer.transform(X_test_raw)
    feature_names = list(transformer.get_feature_names_out())

    return {
        "featured_df": featured_df,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "X_train": pd.DataFrame(X_train_proc, columns=feature_names, index=X_train_raw.index),
        "X_test": pd.DataFrame(X_test_proc, columns=feature_names, index=X_test_raw.index),
        "y_train": y_train,
        "y_test": y_test,
        "transformer": transformer,
        "feature_names": feature_names,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
    }
