"""Module 3.4: Portfolio KPI aggregations, category analytics, and competitor positioning metrics."""

from typing import Any

import numpy as np
import pandas as pd


def compute_portfolio_kpis(opt_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate portfolio-wide baseline vs AI-optimized pricing KPIs."""
    if opt_df.empty:
        return {
            "total_products": 0,
            "avg_current_price": 0.0,
            "avg_recommended_price": 0.0,
            "avg_price_change_pct": 0.0,
            "current_total_revenue": 0.0,
            "recommended_total_revenue": 0.0,
            "revenue_lift": 0.0,
            "revenue_lift_pct": 0.0,
            "current_total_profit": 0.0,
            "recommended_total_profit": 0.0,
            "profit_lift": 0.0,
            "profit_lift_pct": 0.0,
            "total_predicted_demand": 0.0,
            "total_expected_sales": 0.0,
        }

    curr_rev = float(opt_df["current_revenue"].sum())
    rec_rev = float(opt_df["estimated_revenue"].sum())
    curr_prof = float(opt_df["current_profit"].sum())
    rec_prof = float(opt_df["estimated_profit"].sum())

    rev_lift = rec_rev - curr_rev
    prof_lift = rec_prof - curr_prof

    return {
        "total_products": int(len(opt_df)),
        "avg_current_price": round(float(opt_df["current_price"].mean()), 2),
        "avg_recommended_price": round(float(opt_df["recommended_price"].mean()), 2),
        "avg_price_change_pct": round(float(opt_df["pct_change"].mean()), 2),
        "current_total_revenue": round(curr_rev, 2),
        "recommended_total_revenue": round(rec_rev, 2),
        "revenue_lift": round(rev_lift, 2),
        "revenue_lift_pct": round((rev_lift / max(curr_rev, 0.01)) * 100.0, 2),
        "current_total_profit": round(curr_prof, 2),
        "recommended_total_profit": round(rec_prof, 2),
        "profit_lift": round(prof_lift, 2),
        "profit_lift_pct": round((prof_lift / max(curr_prof, 0.01)) * 100.0, 2),
        "total_predicted_demand": round(float(opt_df["predicted_demand"].sum()), 1),
        "total_expected_sales": round(float(opt_df["expected_sales"].sum()), 1),
    }


def compute_category_summary(opt_df: pd.DataFrame) -> pd.DataFrame:
    """Group portfolio optimization results by product category."""
    if opt_df.empty:
        return pd.DataFrame()
    grouped = (
        opt_df.groupby("product_category", as_index=False)
        .agg(
            sku_count=("product_id", "count"),
            avg_current_price=("current_price", "mean"),
            avg_recommended_price=("recommended_price", "mean"),
            avg_competitor_price=("competitor_price", "mean"),
            total_predicted_demand=("predicted_demand", "sum"),
            total_expected_sales=("expected_sales", "sum"),
            current_revenue=("current_revenue", "sum"),
            estimated_revenue=("estimated_revenue", "sum"),
            current_profit=("current_profit", "sum"),
            estimated_profit=("estimated_profit", "sum"),
            avg_margin_pct=("recommended_margin_pct", "mean"),
        )
        .round(2)
    )
    grouped["profit_lift"] = (grouped["estimated_profit"] - grouped["current_profit"]).round(2)
    grouped["revenue_lift"] = (grouped["estimated_revenue"] - grouped["current_revenue"]).round(2)
    return grouped.sort_values("estimated_profit", ascending=False).reset_index(drop=True)


def compute_competitor_positioning(products_df: pd.DataFrame) -> pd.DataFrame:
    """Classify each SKU's competitive price index and inventory health."""
    if products_df.empty:
        return pd.DataFrame()
    df = products_df.copy()
    comp = np.maximum(df["competitor_price"].astype(float), 0.01)
    curr = df["current_price"].astype(float)
    cost = df["cost_price"].astype(float)

    df["price_index"] = ((curr / comp) * 100.0).round(1)
    df["price_gap"] = (curr - comp).round(2)
    df["price_gap_pct"] = (((curr - comp) / comp) * 100.0).round(2)
    df["current_margin_pct"] = (((curr - cost) / np.maximum(curr, 0.01)) * 100.0).round(2)
    df["stock_coverage_ratio"] = (
        df["available_stock"] / np.maximum(df["product_demand"], 1.0)
    ).round(2)

    def _classify_pos(gap_pct: float) -> str:
        if gap_pct <= -5.0:
            return "Undercutting (>5% Below)"
        if gap_pct >= 5.0:
            return "Premium (>5% Above)"
        return "At Parity (±5%)"

    df["competitive_stance"] = df["price_gap_pct"].apply(_classify_pos)

    def _stock_status(cov: float) -> str:
        if cov < 0.8:
            return "Low Stock Risk"
        if cov > 2.2:
            return "Overstocked"
        return "Healthy"

    df["stock_status"] = df["stock_coverage_ratio"].apply(_stock_status)
    return df


def compute_seasonal_and_discount_analytics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute demand & revenue breakdowns across seasonal contexts and discount tiers."""
    if df.empty:
        return {"seasonal": pd.DataFrame(), "discount_bands": pd.DataFrame()}

    seasonal = (
        df.groupby("seasonal_info", as_index=False)
        .agg(
            products=("product_id", "count"),
            avg_demand=("product_demand", "mean"),
            avg_sales=("historical_sales", "mean"),
            total_hist_revenue=("historical_revenue", "sum"),
            avg_discount=("discount_percentage", "mean"),
            avg_rating=("customer_ratings", "mean"),
        )
        .round(2)
        .sort_values("avg_demand", ascending=False)
        .reset_index(drop=True)
    )

    work = df.copy()
    band_labels = ["0% (No Discount)", "1–10%", "11–20%", "21–30%", "30%+"]
    work["discount_band"] = pd.cut(
        work["discount_percentage"],
        bins=[-0.1, 0.01, 10.0, 20.0, 30.0, 100.0],
        labels=band_labels,
    )

    discount_bands = (
        work.groupby("discount_band", as_index=False, observed=False)
        .agg(
            products=("product_id", "count"),
            avg_demand=("product_demand", "mean"),
            avg_price=("current_price", "mean"),
            avg_rating=("customer_ratings", "mean"),
        )
        .fillna(0.0)
        .round(2)
    )
    discount_bands["discount_band"] = discount_bands["discount_band"].astype(str)
    return {"seasonal": seasonal, "discount_bands": discount_bands}
