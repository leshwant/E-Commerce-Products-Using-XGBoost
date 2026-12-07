"""Page 1: Home / AI Executive Dynamic Pricing Dashboard."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import database, feedback, market_analytics, pricing_engine, ui


ui.start_page(
    title="AI Dynamic Pricing Executive Dashboard",
    subtitle="Real-time portfolio optimization powered by XGBoost demand elasticity analytics and business constraints.",
    badge="Live Portfolio Intelligence",
    page_icon="🏠",
)

products_df = database.get_all_products()
if products_df.empty:
    st.warning("No products found in the database. Add products or seed sample data in Settings.")
    st.stop()

ui.render_synthetic_disclosure(products_df)
settings = database.get_settings()
model, artifacts = ui.get_active_pipeline()
model_metrics = artifacts.get("metrics", {})

# Interactive Filter & Strategy Bar
ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.4, 1.2])
with ctrl1:
    default_strat = str(settings.get("default_strategy", "Profit Maximization"))
    strat_idx = config.PRICING_STRATEGIES.index(default_strat) if default_strat in config.PRICING_STRATEGIES else 0
    strategy = st.selectbox("Pricing Strategy", config.PRICING_STRATEGIES, index=strat_idx)
with ctrl2:
    all_cats = sorted(products_df["product_category"].unique().tolist())
    selected_cats = st.multiselect("Filter Categories", all_cats, default=all_cats)
with ctrl3:
    all_seasons = sorted(products_df["seasonal_info"].unique().tolist())
    selected_seasons = st.multiselect("Filter Seasons", all_seasons, default=all_seasons)

filtered_df = products_df[
    products_df["product_category"].isin(selected_cats)
    & products_df["seasonal_info"].isin(selected_seasons)
].copy()

if filtered_df.empty:
    st.info("No products match the selected category and season filters.")
    st.stop()

with st.spinner("Running XGBoost demand predictions & portfolio price optimization..."):
    opt_df = pricing_engine.optimize_portfolio(
        filtered_df,
        strategy=strategy,
        settings=settings,
        model=model,
        artifacts=artifacts,
    )

kpis = market_analytics.compute_portfolio_kpis(opt_df)
cat_summary = market_analytics.compute_category_summary(opt_df)
currency = str(settings.get("currency_symbol", "$"))

# Row 1: Core Executive KPI Cards
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    ui.render_kpi_card(
        "Products Analyzed",
        f"{kpis['total_products']:,}",
        f"{len(cat_summary)} active categories",
        "neutral",
        "blue",
    )
with k2:
    ui.render_kpi_card(
        "Avg Selling Price",
        f"{currency}{kpis['avg_current_price']:,.2f}",
        "Current catalog mean",
        "neutral",
        "cyan",
    )
with k3:
    delta_tone = "positive" if kpis["avg_price_change_pct"] >= 0 else "neutral"
    ui.render_kpi_card(
        "Recommended Price",
        f"{currency}{kpis['avg_recommended_price']:,.2f}",
        f"{kpis['avg_price_change_pct']:+.2f}% avg shift",
        delta_tone,
        "blue",
    )
with k4:
    rev_tone = "positive" if kpis["revenue_lift"] >= 0 else "negative"
    ui.render_kpi_card(
        "Expected Revenue",
        f"{currency}{kpis['recommended_total_revenue']:,.0f}",
        f"{kpis['revenue_lift']:+,.0f} ({kpis['revenue_lift_pct']:+.1f}%)",
        rev_tone,
        "emerald",
    )
with k5:
    prof_tone = "positive" if kpis["profit_lift"] >= 0 else "negative"
    ui.render_kpi_card(
        "Estimated Profit",
        f"{currency}{kpis['recommended_total_profit']:,.0f}",
        f"{kpis['profit_lift']:+,.0f} ({kpis['profit_lift_pct']:+.1f}%)",
        prof_tone,
        "amber",
    )

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

# Charts Row 1: Price Comparison & Category Profit Lift
ch1, ch2 = st.columns(2)
with ch1:
    top_skus = opt_df.assign(abs_lift=opt_df["profit_lift"].abs()).sort_values("abs_lift", ascending=False).head(12)
    fig_prices = go.Figure()
    fig_prices.add_trace(
        go.Bar(
            name="Current Price",
            x=top_skus["product_id"],
            y=top_skus["current_price"],
            marker_color=ui.PLOTLY_COLORS["slate"],
            hovertext=top_skus["product_name"],
        )
    )
    fig_prices.add_trace(
        go.Bar(
            name="AI Recommended",
            x=top_skus["product_id"],
            y=top_skus["recommended_price"],
            marker_color=ui.PLOTLY_COLORS["blue"],
            hovertext=top_skus["product_name"],
        )
    )
    fig_prices.add_trace(
        go.Scatter(
            name="Competitor Price",
            x=top_skus["product_id"],
            y=top_skus["competitor_price"],
            mode="markers+lines",
            marker=dict(color=ui.PLOTLY_COLORS["amber"], size=8, symbol="diamond"),
            line=dict(color=ui.PLOTLY_COLORS["amber"], width=2, dash="dot"),
        )
    )
    fig_prices.update_layout(barmode="group")
    ui.style_plotly_chart(
        fig_prices,
        title="Top 12 SKUs: Current vs AI vs Competitor Price",
        height=410,
        xaxis_title="Product ID",
        yaxis_title=f"Price ({currency})",
    )
    st.plotly_chart(fig_prices, use_container_width=True)

with ch2:
    fig_cat = go.Figure()
    fig_cat.add_trace(
        go.Bar(
            name="Baseline Profit",
            x=cat_summary["product_category"],
            y=cat_summary["current_profit"],
            marker_color="#94A3B8",
        )
    )
    fig_cat.add_trace(
        go.Bar(
            name="AI-Optimized Profit",
            x=cat_summary["product_category"],
            y=cat_summary["estimated_profit"],
            marker_color=ui.PLOTLY_COLORS["emerald"],
        )
    )
    fig_cat.update_layout(barmode="group")
    ui.style_plotly_chart(
        fig_cat,
        title="Estimated Profit by Category",
        height=410,
        xaxis_title="Product Category",
        yaxis_title=f"Estimated Profit ({currency})",
    )
    st.plotly_chart(fig_cat, use_container_width=True)

# Charts Row 2: Demand Analysis & Sales Performance
ch3, ch4 = st.columns(2)
with ch3:
    fig_demand = px.scatter(
        opt_df,
        x="competitor_diff_pct",
        y="predicted_demand",
        size="available_stock",
        color="product_category",
        hover_name="product_name",
        hover_data=["product_id", "current_price", "recommended_price", "estimated_profit"],
        color_discrete_sequence=[
            "#0B1528", "#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#6366F1"
        ],
    )
    fig_demand.add_vline(x=0, line_dash="dash", line_color="#64748B", annotation_text="Competitor Parity")
    ui.style_plotly_chart(
        fig_demand,
        title="Demand vs Competitor Price Gap (%)",
        height=400,
        xaxis_title="Recommended Price vs Competitor (%)",
        yaxis_title="Predicted Demand (Units)",
    )
    st.plotly_chart(fig_demand, use_container_width=True)

with ch4:
    fig_sales = go.Figure()
    fig_sales.add_trace(
        go.Bar(
            name="Historical Sales (Units)",
            x=cat_summary["product_category"],
            y=filtered_df.groupby("product_category")["historical_sales"].sum().reindex(cat_summary["product_category"]).values,
            marker_color=ui.PLOTLY_COLORS["navy"],
        )
    )
    fig_sales.add_trace(
        go.Bar(
            name="Expected Sales (AI Price)",
            x=cat_summary["product_category"],
            y=cat_summary["total_expected_sales"],
            marker_color=ui.PLOTLY_COLORS["cyan"],
        )
    )
    fig_sales.update_layout(barmode="group")
    ui.style_plotly_chart(
        fig_sales,
        title="Sales Volume: Historical vs Expected AI Units",
        height=400,
        xaxis_title="Product Category",
        yaxis_title="Sales Units",
    )
    st.plotly_chart(fig_sales, use_container_width=True)

# Portfolio Recommendations Action Table
ui.section_header("Portfolio Pricing Recommendations & Quick Actions")

act1, act2, act3 = st.columns([2, 1, 1.2])
with act1:
    st.caption(
        f"Active XGBoost Model R² = **{model_metrics.get('r2', 0):.3f}** | "
        f"RMSE = **{model_metrics.get('rmse', 0):.2f}** units | "
        f"Min Margin Floor = **{settings.get('min_profit_margin_pct', 15.0):.1f}%**"
    )
with act2:
    csv_bytes = opt_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export CSV",
        data=csv_bytes,
        file_name=f"pricing_recommendations_{strategy.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        use_container_width=True,
    )
with act3:
    if st.button("Apply Profit-Lift Prices", type="primary", use_container_width=True):
        positive_rows = opt_df[opt_df["profit_lift"] > 0.01]
        if positive_rows.empty:
            st.info("All filtered products are already at profit-optimal prices.")
        else:
            applied_count = 0
            for _, row in positive_rows.iterrows():
                feedback.apply_recommended_price(
                    product_id=row["product_id"],
                    recommendation=row.to_dict(),
                    trigger_source="Dashboard Batch Apply",
                )
                applied_count += 1
            st.success(f"Applied AI-recommended prices for {applied_count} products and logged to SQLite.")
            st.rerun()

display_cols = [
    "product_id",
    "product_name",
    "product_category",
    "current_price",
    "competitor_price",
    "recommended_price",
    "pct_change",
    "predicted_demand",
    "expected_sales",
    "estimated_revenue",
    "estimated_profit",
    "profit_lift",
    "recommended_margin_pct",
]
st.dataframe(
    opt_df[display_cols].rename(
        columns={
            "product_id": "Product ID",
            "product_name": "Product Name",
            "product_category": "Category",
            "current_price": "Current ($)",
            "competitor_price": "Competitor ($)",
            "recommended_price": "AI Price ($)",
            "pct_change": "Change (%)",
            "predicted_demand": "Pred. Demand",
            "expected_sales": "Exp. Sales",
            "estimated_revenue": "Est. Revenue ($)",
            "estimated_profit": "Est. Profit ($)",
            "profit_lift": "Profit Lift ($)",
            "recommended_margin_pct": "Margin (%)",
        }
    ),
    use_container_width=True,
    height=380,
    hide_index=True,
)
