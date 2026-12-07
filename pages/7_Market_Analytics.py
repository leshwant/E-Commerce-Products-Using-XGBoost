"""Page 7: E-Commerce Market, Seasonal, Discount & Inventory Analytics."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import database, market_analytics, ui


ui.start_page(
    title="Market Analytics & Demand Intelligence",
    subtitle="Explore category revenue structures, seasonal velocity shifts, discount elasticity, and inventory health.",
    badge="Market Analytics",
    page_icon="📊",
)

products_df = database.get_all_products()
if products_df.empty:
    st.warning("No products in catalog.")
    st.stop()

data_scope = st.radio(
    "Analytics Dataset Scope",
    ["Active Catalog (SQLite)", "Full Historical Training Dataset (processed_data.csv)"],
    horizontal=True,
)

if data_scope == "Full Historical Training Dataset (processed_data.csv)" and config.PROCESSED_DATA_PATH.exists():
    df_view = pd.read_csv(config.PROCESSED_DATA_PATH)
else:
    df_view = products_df.copy()

settings = database.get_settings()
currency = str(settings.get("currency_symbol", "$"))

pos_df = market_analytics.compute_competitor_positioning(df_view)
sd_analytics = market_analytics.compute_seasonal_and_discount_analytics(df_view)

# Top KPIs
k1, k2, k3, k4 = st.columns(4)
with k1:
    ui.render_kpi_card("Records Analyzed", f"{len(df_view):,}", data_scope.split("(")[0].strip(), "neutral", "blue")
with k2:
    ui.render_kpi_card("Historical Revenue", f"{currency}{df_view['historical_revenue'].sum():,.0f}", f"Avg disc {df_view['discount_percentage'].mean():.1f}%", "neutral", "emerald")
with k3:
    ui.render_kpi_card("Avg Product Demand", f"{df_view['product_demand'].mean():.1f}", f"Avg rating ★ {df_view['customer_ratings'].mean():.2f}", "neutral", "cyan")
with k4:
    low_stock_cnt = int((pos_df["stock_status"] == "Low Stock Risk").sum())
    ui.render_kpi_card("Low Stock Alerts", f"{low_stock_cnt}", f"Overstocked SKUs: {int((pos_df['stock_status'] == 'Overstocked').sum())}", "negative" if low_stock_cnt > 0 else "positive", "amber")

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    cat_agg = (
        pos_df.groupby("product_category", as_index=False)
        .agg(
            avg_demand=("product_demand", "mean"),
            total_revenue=("historical_revenue", "sum"),
            avg_margin=("current_margin_pct", "mean"),
        )
        .round(2)
    )
    fig_cat = px.bar(
        cat_agg,
        x="product_category",
        y="total_revenue",
        color="avg_margin",
        color_continuous_scale=["#1B365D", "#2563EB", "#10B981"],
        hover_data=["avg_demand", "avg_margin"],
    )
    ui.style_plotly_chart(
        fig_cat,
        title="Historical Revenue & Margin % by Category",
        height=400,
        xaxis_title="Category",
        yaxis_title=f"Revenue ({currency})",
    )
    st.plotly_chart(fig_cat, use_container_width=True)

with c2:
    seasonal_df = sd_analytics["seasonal"]
    fig_season = go.Figure()
    fig_season.add_trace(
        go.Bar(
            name="Avg Demand (Units)",
            x=seasonal_df["seasonal_info"],
            y=seasonal_df["avg_demand"],
            marker_color=ui.PLOTLY_COLORS["blue"],
        )
    )
    fig_season.add_trace(
        go.Bar(
            name="Avg Historical Sales",
            x=seasonal_df["seasonal_info"],
            y=seasonal_df["avg_sales"],
            marker_color=ui.PLOTLY_COLORS["navy"],
        )
    )
    fig_season.update_layout(barmode="group")
    ui.style_plotly_chart(
        fig_season,
        title="Seasonal Demand vs Historical Sales",
        height=400,
        xaxis_title="Seasonal Period",
        yaxis_title="Average Units",
    )
    st.plotly_chart(fig_season, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    disc_df = sd_analytics["discount_bands"]
    fig_disc = px.bar(
        disc_df,
        x="discount_band",
        y="avg_demand",
        text="products",
        color_discrete_sequence=[ui.PLOTLY_COLORS["cyan"]],
    )
    fig_disc.update_traces(texttemplate="%{text} SKUs", textposition="outside")
    ui.style_plotly_chart(
        fig_disc,
        title="Discount Band Impact on Demand",
        height=390,
        xaxis_title="Discount Tier",
        yaxis_title="Avg Demand (Units)",
    )
    st.plotly_chart(fig_disc, use_container_width=True)

with c4:
    fig_stock = px.scatter(
        pos_df,
        x="available_stock",
        y="product_demand",
        color="stock_status",
        size="current_price",
        hover_name="product_name",
        hover_data=["product_id", "stock_coverage_ratio", "current_margin_pct"],
        color_discrete_map={
            "Healthy": "#10B981",
            "Low Stock Risk": "#EF4444",
            "Overstocked": "#F59E0B",
        },
    )
    ui.style_plotly_chart(
        fig_stock,
        title="Stock vs Demand Coverage Matrix",
        height=390,
        xaxis_title="Available Stock (Units)",
        yaxis_title="Product Demand (Units)",
    )
    st.plotly_chart(fig_stock, use_container_width=True)

st.subheader("Seasonal Performance Summary")
st.dataframe(seasonal_df, use_container_width=True, hide_index=True)
