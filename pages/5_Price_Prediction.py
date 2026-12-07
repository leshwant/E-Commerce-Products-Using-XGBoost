"""Page 5: Module 2.4 - XGBoost Demand Prediction, Price Elasticity Curve & Local SHAP Explanations."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import config
from src import database, prediction, pricing_engine, ui


ui.start_page(
    title="AI Demand & Price Prediction",
    subtitle="Inspect XGBoost demand forecasts, expected revenue/profit across candidate prices, and local SHAP explainability.",
    badge="XGBoost Inference + SHAP",
    page_icon="🔮",
)

products_df = database.get_all_products()
settings = database.get_settings()
currency = str(settings.get("currency_symbol", "$"))
model, artifacts = ui.get_active_pipeline()

input_mode = st.radio(
    "Prediction Input Mode",
    ["Select Catalog Product", "Custom What-If Product Scenario"],
    horizontal=True,
)

strategy = st.selectbox("Optimization Lens for Recommended Price", config.PRICING_STRATEGIES, index=0)

if input_mode == "Select Catalog Product" and not products_df.empty:
    prod_options = {
        f"{r['product_id']} — {r['product_name']} ({r['product_category']})": r["product_id"]
        for _, r in products_df.iterrows()
    }
    chosen_label = st.selectbox("Choose Catalog Product", list(prod_options.keys()))
    product = database.get_product_by_id(prod_options[chosen_label])
else:
    ui.section_header("Custom What-If Scenario Parameters")
    w1, w2, w3 = st.columns(3)
    with w1:
        w_name = st.text_input("Scenario Product Name", "Custom Aero Pro Headset")
        w_cat = st.selectbox("Category", config.CATEGORIES)
        w_season = st.selectbox("Seasonal Info", config.SEASONS)
    with w2:
        w_cost = st.number_input("Cost Price ($)", min_value=1.0, value=45.0, step=1.0)
        w_price = st.number_input("Current Selling Price ($)", min_value=2.0, value=95.0, step=1.0)
        w_comp = st.number_input("Competitor Price ($)", min_value=2.0, value=92.0, step=1.0)
    with w3:
        w_stock = st.number_input("Available Stock", min_value=1, value=140, step=10)
        w_hist_sales = st.number_input("Historical Sales (Units)", min_value=1.0, value=110.0, step=5.0)
        w_rating = st.slider("Customer Ratings", 1.0, 5.0, 4.45, 0.05)
        w_disc = st.slider("Discount (%)", 0.0, 60.0, 10.0, 1.0)

    product = {
        "product_id": "CUSTOM-WHATIF",
        "product_name": w_name,
        "product_category": w_cat,
        "cost_price": w_cost,
        "current_price": w_price,
        "competitor_price": w_comp,
        "product_demand": w_hist_sales,
        "available_stock": int(w_stock),
        "historical_sales": w_hist_sales,
        "customer_ratings": w_rating,
        "discount_percentage": w_disc,
        "seasonal_info": w_season,
        "historical_revenue": round(w_hist_sales * w_price, 2),
    }

if not product:
    st.error("Unable to load product data.")
    st.stop()

opt_res = pricing_engine.optimize_product_price(
    product=product,
    strategy=strategy,
    settings=settings,
    model=model,
    artifacts=artifacts,
)

# Product showcase banner (full width) followed by full-width KPI strip
with st.container(border=True):
    hc1, hc2 = st.columns([1, 4.2])
    with hc1:
        st.image(ui.get_product_thumbnail(product), width=155)
    with hc2:
        st.markdown(f"### {product['product_name']}")
        st.caption(
            f"**ID:** {product['product_id']} · **Category:** {product['product_category']} · "
            f"**Season:** {product['seasonal_info']} · **Stock:** {int(product['available_stock'])} units · "
            f"**Cost:** {currency}{float(product['cost_price']):,.2f} · "
            f"**Competitor:** {currency}{float(product['competitor_price']):,.2f} · "
            f"**Rating:** ★ {float(product['customer_ratings']):.2f}"
        )
        st.info(opt_res["explanation"])

p1, p2, p3, p4, p5 = st.columns(5)
with p1:
    ui.render_kpi_card(
        "Predicted Demand",
        f"{opt_res['predicted_demand']:.1f}",
        f"Baseline: {opt_res['current_predicted_demand']:.1f} units",
        "neutral",
        "blue",
    )
with p2:
    ui.render_kpi_card(
        "Expected Sales",
        f"{opt_res['expected_sales']:.1f}",
        f"Stock cap: {int(product['available_stock'])}",
        "neutral",
        "cyan",
    )
with p3:
    tone = "positive" if opt_res["price_difference"] >= 0 else "neutral"
    ui.render_kpi_card(
        "Recommended Price",
        f"{currency}{opt_res['recommended_price']:,.2f}",
        f"{opt_res['pct_change']:+.2f}% vs {currency}{opt_res['current_price']:,.2f}",
        tone,
        "blue",
    )
with p4:
    rtone = "positive" if opt_res["revenue_lift"] >= 0 else "negative"
    ui.render_kpi_card(
        "Est. Revenue",
        f"{currency}{opt_res['estimated_revenue']:,.2f}",
        f"{opt_res['revenue_lift']:+,.2f} vs current",
        rtone,
        "emerald",
    )
with p5:
    ptone = "positive" if opt_res["profit_lift"] >= 0 else "negative"
    ui.render_kpi_card(
        "Est. Profit",
        f"{currency}{opt_res['estimated_profit']:,.2f}",
        f"{opt_res['profit_lift']:+,.2f} ({opt_res['recommended_margin_pct']:.1f}% margin)",
        ptone,
        "amber",
    )

st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
if st.button("Save Prediction Snapshot to SQLite History", type="secondary"):
    database.log_prediction(
        {
            "product_id": opt_res["product_id"],
            "product_name": opt_res["product_name"],
            "strategy": opt_res["strategy"],
            "current_price": opt_res["current_price"],
            "recommended_price": opt_res["recommended_price"],
            "price_difference": opt_res["price_difference"],
            "pct_change": opt_res["pct_change"],
            "predicted_demand": opt_res["predicted_demand"],
            "expected_sales": opt_res["expected_sales"],
            "estimated_revenue": opt_res["estimated_revenue"],
            "estimated_profit": opt_res["estimated_profit"],
            "competitor_price": opt_res["competitor_price"],
            "explanation": opt_res["explanation"],
            "applied": 0,
        }
    )
    st.success("Saved prediction snapshot to SQLite `prediction_history`.")

# Price-Demand & Profit Curve + Explainable AI
curve_df = opt_res["curve_df"]
bounds = opt_res["bounds"]

c_left, c_right = st.columns([1.35, 1.0])
with c_left:
    fig_curve = make_subplots(specs=[[{"secondary_y": True}]])
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["price"],
            y=curve_df["estimated_profit"],
            name=f"Estimated Profit ({currency})",
            mode="lines",
            line=dict(color=ui.PLOTLY_COLORS["emerald"], width=3),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.08)",
        ),
        secondary_y=False,
    )
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["price"],
            y=curve_df["predicted_demand"],
            name="Predicted Demand (Units)",
            mode="lines",
            line=dict(color=ui.PLOTLY_COLORS["blue"], width=2.5),
        ),
        secondary_y=True,
    )
    fig_curve.add_vline(x=opt_res["current_price"], line_dash="dot", line_color="#64748B", annotation_text="Current", annotation_position="top left")
    fig_curve.add_vline(x=opt_res["competitor_price"], line_dash="dash", line_color="#F59E0B", annotation_text="Comp", annotation_position="bottom right")
    fig_curve.add_vline(x=opt_res["recommended_price"], line_dash="solid", line_color="#0B1528", annotation_text="AI Price", annotation_position="top right")

    fig_curve.update_layout(
        title=dict(
            text="Price Elasticity & Profit Curve",
            font=dict(size=14, color="#0B1528"),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            yref="container",
        ),
        height=430,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        margin=dict(l=54, r=54, t=90, b=52),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    fig_curve.update_xaxes(title_text=f"Candidate Price ({currency}) [{currency}{bounds['low_bound']:,.0f}–{currency}{bounds['high_bound']:,.0f}]", automargin=True)
    fig_curve.update_yaxes(title_text=f"Est. Profit ({currency})", secondary_y=False, automargin=True)
    fig_curve.update_yaxes(title_text="Pred. Demand (Units)", secondary_y=True, automargin=True)
    st.plotly_chart(fig_curve, use_container_width=True)

with c_right:
    rec_product = dict(product)
    rec_product["current_price"] = opt_res["recommended_price"]
    shap_local = prediction.explain_single_prediction(rec_product, model=model, artifacts=artifacts, top_n=10)
    contrib = shap_local["contributions"]
    if not contrib.empty:
        colors = [
            ui.PLOTLY_COLORS["emerald"] if v >= 0 else ui.PLOTLY_COLORS["rose"]
            for v in contrib["shap_value"]
        ]
        fig_local = go.Figure(
            go.Bar(
                x=contrib["shap_value"],
                y=contrib["feature"],
                orientation="h",
                marker_color=colors,
            )
        )
        ui.style_plotly_chart(
            fig_local,
            title="Local Demand Drivers (SHAP)",
            height=430,
            xaxis_title="Impact on Demand (Units)",
            yaxis_title="",
        )
        st.plotly_chart(fig_local, use_container_width=True)
    else:
        imp_df = artifacts["feature_importance"].head(10).sort_values("importance", ascending=True)
        fig_imp = go.Figure(
            go.Bar(x=imp_df["importance"], y=imp_df["feature"], orientation="h", marker_color=ui.PLOTLY_COLORS["navy"])
        )
        ui.style_plotly_chart(fig_imp, title="Global Feature Importance", height=420)
        st.plotly_chart(fig_imp, use_container_width=True)
