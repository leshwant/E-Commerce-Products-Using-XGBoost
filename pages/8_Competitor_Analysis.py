"""Page 8: Competitor Price Benchmarking & Competitive Shock Simulator."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import database, feedback, market_analytics, pricing_engine, ui


ui.start_page(
    title="Competitor Price Analysis & Response Simulator",
    subtitle="Benchmark SKU price positioning against competitors, spot margin opportunities, and simulate competitor price wars.",
    badge="Competitive Intelligence",
    page_icon="⚔️",
)

products_df = database.get_all_products()
if products_df.empty:
    st.warning("No products in catalog.")
    st.stop()

settings = database.get_settings()
currency = str(settings.get("currency_symbol", "$"))
model, artifacts = ui.get_active_pipeline()
pos_df = market_analytics.compute_competitor_positioning(products_df)

# KPI Row
avg_index = float(pos_df["price_index"].mean())
undercut_cnt = int((pos_df["competitive_stance"] == "Undercutting (>5% Below)").sum())
parity_cnt = int((pos_df["competitive_stance"] == "At Parity (±5%)").sum())
premium_cnt = int((pos_df["competitive_stance"] == "Premium (>5% Above)").sum())

c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.render_kpi_card("Avg Price Index", f"{avg_index:.1f}", "100 = Exact Competitor Parity", "neutral", "blue")
with c2:
    ui.render_kpi_card("Undercutting", f"{undercut_cnt}", ">5% below competitor", "positive", "emerald")
with c3:
    ui.render_kpi_card("At Parity (±5%)", f"{parity_cnt}", "Competitive sweet spot", "neutral", "cyan")
with c4:
    ui.render_kpi_card("Premium Priced", f"{premium_cnt}", ">5% above competitor", "negative" if premium_cnt > len(pos_df) * 0.4 else "neutral", "amber")

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

g1, g2 = st.columns(2)
with g1:
    fig_gap = px.scatter(
        pos_df,
        x="price_gap_pct",
        y="current_margin_pct",
        size="product_demand",
        color="competitive_stance",
        hover_name="product_name",
        hover_data=["product_id", "current_price", "competitor_price"],
        color_discrete_map={
            "Undercutting (>5% Below)": "#10B981",
            "At Parity (±5%)": "#2563EB",
            "Premium (>5% Above)": "#EF4444",
        },
    )
    fig_gap.add_vline(x=0, line_dash="dash", line_color="#0B1528", annotation_text="Parity")
    ui.style_plotly_chart(
        fig_gap,
        title="Price Gap (%) vs Gross Margin (%)",
        height=410,
        xaxis_title="Price Gap vs Competitor (%)",
        yaxis_title="Gross Margin (%)",
    )
    st.plotly_chart(fig_gap, use_container_width=True)

with g2:
    cat_comp = (
        pos_df.groupby("product_category", as_index=False)
        .agg(
            avg_our_price=("current_price", "mean"),
            avg_comp_price=("competitor_price", "mean"),
            avg_price_index=("price_index", "mean"),
        )
        .round(2)
    )
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(name="Our Avg Price", x=cat_comp["product_category"], y=cat_comp["avg_our_price"], marker_color=ui.PLOTLY_COLORS["navy"]))
    fig_bar.add_trace(go.Bar(name="Competitor Avg Price", x=cat_comp["product_category"], y=cat_comp["avg_comp_price"], marker_color=ui.PLOTLY_COLORS["amber"]))
    fig_bar.update_layout(barmode="group")
    ui.style_plotly_chart(
        fig_bar,
        title="Category Avg Price vs Competitor",
        height=410,
        xaxis_title="Product Category",
        yaxis_title=f"Average Price ({currency})",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# Competitive Shock Simulator
ui.section_header("What-If Competitive Shock Simulator")
sim1, sim2, sim3 = st.columns([1.3, 1.3, 1.4])
with sim1:
    shock_pct = st.slider("Competitor Market Price Shift (%)", -25, 25, -10, 1)
with sim2:
    sim_cat = st.selectbox("Target Category", ["All Categories"] + sorted(products_df["product_category"].unique().tolist()))
with sim3:
    sim_strat = st.selectbox("AI Counter-Strategy", config.PRICING_STRATEGIES, index=1)

sim_base = products_df if sim_cat == "All Categories" else products_df[products_df["product_category"] == sim_cat]
sim_shifted = sim_base.copy()
sim_shifted["competitor_price"] = (sim_shifted["competitor_price"] * (1.0 + shock_pct / 100.0)).round(2)

before_opt = pricing_engine.optimize_portfolio(sim_base, strategy=sim_strat, settings=settings, model=model, artifacts=artifacts)
after_opt = pricing_engine.optimize_portfolio(sim_shifted, strategy=sim_strat, settings=settings, model=model, artifacts=artifacts)

s1, s2, s3 = st.columns(3)
s1.metric(
    "Simulated Comp. Avg",
    f"{currency}{sim_shifted['competitor_price'].mean():,.2f}",
    f"{shock_pct:+d}% shock",
)
s2.metric(
    "Counter-Recommended Avg",
    f"{currency}{after_opt['recommended_price'].mean():,.2f}",
    f"{after_opt['recommended_price'].mean() - before_opt['recommended_price'].mean():+,.2f} vs pre-shock",
)
s3.metric(
    "Projected Profit",
    f"{currency}{after_opt['estimated_profit'].sum():,.0f}",
    f"{after_opt['estimated_profit'].sum() - before_opt['estimated_profit'].sum():+,.0f} impact",
)

# Quick Single Competitor Price Update
ui.section_header("Quick Competitor Price Update (Feedback Trigger)")
qc1, qc2, qc3 = st.columns([2, 1, 1])
with qc1:
    sku_sel = st.selectbox(
        "Product",
        [f"{r['product_id']} — {r['product_name']}" for _, r in products_df.iterrows()],
        key="comp_quick_sku",
    )
    sku_id = sku_sel.split(" — ")[0]
    sku_row = database.get_product_by_id(sku_id)
with qc2:
    new_cp = st.number_input("New Competitor Price ($)", min_value=0.5, value=float(sku_row["competitor_price"]), step=1.0, key="comp_quick_val")
with qc3:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button("Update & Recalculate", type="primary", use_container_width=True):
        out = feedback.process_market_feedback(
            product_id=sku_id,
            new_competitor_price=new_cp,
            strategy="Competitive Pricing",
            notes="Updated from Competitor Analysis page.",
        )
        st.success(f"Competitor price updated for {sku_id}. New Competitive AI Price: {currency}{out['recommendation']['recommended_price']:,.2f}.")
        st.rerun()

st.subheader("Full Competitor Positioning Table")
st.dataframe(
    pos_df[
        [
            "product_id",
            "product_name",
            "product_category",
            "current_price",
            "competitor_price",
            "price_gap",
            "price_gap_pct",
            "price_index",
            "competitive_stance",
            "current_margin_pct",
            "stock_status",
        ]
    ],
    use_container_width=True,
    height=380,
    hide_index=True,
)
