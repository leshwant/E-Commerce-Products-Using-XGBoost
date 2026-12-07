"""Page 6: Module 3 - Dynamic Price Optimization, Strategy Comparison & Market Feedback Loop."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from src import database, feedback, pricing_engine, ui


ui.start_page(
    title="Module 3 · Dynamic Price Optimization & Feedback Loop",
    subtitle="Compare Competitive, Profit-Maximization, and Demand-Based pricing strategies and respond to real-time market updates.",
    badge="Module 3 Engine",
    page_icon="⚡",
)

products_df = database.get_all_products()
if products_df.empty:
    st.warning("No products available in SQLite catalog.")
    st.stop()

settings = database.get_settings()
currency = str(settings.get("currency_symbol", "$"))
model, artifacts = ui.get_active_pipeline()

tab_single, tab_feedback, tab_batch = st.tabs(
    [
        "Single-Product Strategy Comparison",
        "Market Feedback & Continuous Retraining",
        "Portfolio Batch Optimization",
    ]
)

with tab_single:
    prod_map = {
        f"{r['product_id']} — {r['product_name']} ({r['product_category']})": r["product_id"]
        for _, r in products_df.iterrows()
    }
    selected_label = st.selectbox("Select Product to Optimize", list(prod_map.keys()))
    selected_id = prod_map[selected_label]
    product = database.get_product_by_id(selected_id)

    all_strats = pricing_engine.compare_all_strategies(
        product=product,
        settings=settings,
        model=model,
        artifacts=artifacts,
    )

    # Full-width Product Context Banner
    bounds = all_strats["Profit Maximization"]["bounds"]
    with st.container(border=True):
        ctx1, ctx2 = st.columns([1, 4.2])
        with ctx1:
            st.image(ui.get_product_thumbnail(product), width=145)
        with ctx2:
            st.markdown(f"### {product['product_name']}")
            st.caption(
                f"Cost: {currency}{float(product['cost_price']):,.2f} · "
                f"Current: {currency}{float(product['current_price']):,.2f} · "
                f"Competitor: {currency}{float(product['competitor_price']):,.2f} · "
                f"Stock: {int(product['available_stock'])} · "
                f"Season: {product['seasonal_info']} · Rating: ★ {float(product['customer_ratings']):.2f}"
            )
            st.markdown(
                f"**Guardrails:** Min Margin Floor = `{currency}{bounds['margin_floor']:,.2f}` "
                f"({bounds['min_margin_pct']:.1f}%) | Corridor = "
                f"`[{currency}{bounds['low_bound']:,.2f}, {currency}{bounds['high_bound']:,.2f}]`"
            )

    # Full-width 3-Strategy Comparison Cards
    scols = st.columns(3)
    for col, strat_name in zip(scols, config.PRICING_STRATEGIES):
        res = all_strats[strat_name]
        with col:
            with st.container(border=True):
                st.markdown(f"**{strat_name}**")
                st.metric(
                    "AI Price",
                    f"{currency}{res['recommended_price']:,.2f}",
                    f"{res['price_difference']:+.2f} ({res['pct_change']:+.1f}%)",
                )
                st.write(
                    f"- **Pred. Demand:** {res['predicted_demand']:.1f} units\n"
                    f"- **Exp. Sales:** {res['expected_sales']:.1f} units\n"
                    f"- **Est. Revenue:** {currency}{res['estimated_revenue']:,.2f} ({res['revenue_lift']:+,.2f})\n"
                    f"- **Est. Profit:** {currency}{res['estimated_profit']:,.2f} ({res['profit_lift']:+,.2f})\n"
                    f"- **vs Competitor:** {res['competitor_diff']:+.2f} ({res['competitor_diff_pct']:+.1f}%)\n"
                    f"- **Gross Margin:** {res['recommended_margin_pct']:.1f}%"
                )
                if st.button(f"Apply {strat_name.split()[0]} Price", key=f"apply_{strat_name}", type="primary", use_container_width=True):
                    feedback.apply_recommended_price(
                        product_id=selected_id,
                        recommendation=res,
                        trigger_source=f"Optimizer Apply ({strat_name})",
                    )
                    st.success(f"Updated {selected_id} price to {currency}{res['recommended_price']:,.2f} in SQLite!")
                    st.rerun()

    st.markdown("#### Strategy Explanations & Guardrail Audit")
    for strat_name in config.PRICING_STRATEGIES:
        st.info(f"**{strat_name}:** {all_strats[strat_name]['explanation']}")

    # Multi-Strategy Overlay Chart on Price Grid
    curve_df = all_strats["Profit Maximization"]["curve_df"]
    fig_opt = go.Figure()
    fig_opt.add_trace(
        go.Scatter(
            x=curve_df["price"],
            y=curve_df["estimated_profit"],
            name=f"Estimated Profit ({currency})",
            line=dict(color=ui.PLOTLY_COLORS["emerald"], width=3),
        )
    )
    fig_opt.add_trace(
        go.Scatter(
            x=curve_df["price"],
            y=curve_df["estimated_revenue"],
            name=f"Estimated Revenue ({currency})",
            line=dict(color=ui.PLOTLY_COLORS["blue"], width=2, dash="dot"),
        )
    )

    marker_colors = {
        "Competitive Pricing": "#F59E0B",
        "Profit Maximization": "#0B1528",
        "Demand-Based Pricing": "#0EA5E9",
    }
    for strat_name, color in marker_colors.items():
        r = all_strats[strat_name]
        fig_opt.add_trace(
            go.Scatter(
                x=[r["recommended_price"]],
                y=[r["estimated_profit"]],
                mode="markers+text",
                name=strat_name,
                text=[f"{strat_name.split()[0]}: {currency}{r['recommended_price']:,.2f}"],
                textposition="top center",
                marker=dict(size=12, color=color, symbol="diamond"),
            )
        )

    ui.style_plotly_chart(
        fig_opt,
        title="Revenue & Profit Surface with Strategy Recommendations",
        height=410,
        xaxis_title=f"Candidate Price ({currency})",
        yaxis_title=f"Amount ({currency})",
    )
    st.plotly_chart(fig_opt, use_container_width=True)

with tab_feedback:
    ui.section_header("3.5 Real-Time Market Feedback & Model Adaptation")
    st.caption(
        "Submit observed market updates (competitor price shifts, new sales velocity, inventory changes, or seasonal promos). "
        "Updates sync back to SQLite and Module 1's training dataset (`processed_data.csv`), immediately recalculate AI prices, "
        "and allow one-click XGBoost retraining. Note: No live external marketplace API is assumed; updates are user-triggered or simulated."
    )

    fb_map = {
        f"{r['product_id']} — {r['product_name']}": r["product_id"]
        for _, r in products_df.iterrows()
    }
    fb_label = st.selectbox("Select SKU for Market Update", list(fb_map.keys()), key="fb_sku")
    fb_id = fb_map[fb_label]
    fb_prod = database.get_product_by_id(fb_id)

    with st.form("market_feedback_form"):
        f1, f2, f3 = st.columns(3)
        with f1:
            new_comp = st.number_input(
                "Updated Competitor Price ($)",
                min_value=0.50,
                value=float(fb_prod["competitor_price"]),
                step=1.0,
            )
            new_sales = st.number_input(
                "Newly Observed Sales Units",
                min_value=0.0,
                value=float(fb_prod["product_demand"]),
                step=2.0,
            )
        with f2:
            new_stock = st.number_input(
                "Updated Available Stock",
                min_value=0,
                value=int(fb_prod["available_stock"]),
                step=5,
            )
            new_disc = st.slider(
                "Updated Promotional Discount (%)",
                0.0,
                75.0,
                float(fb_prod["discount_percentage"]),
                1.0,
            )
        with f3:
            s_idx = config.SEASONS.index(fb_prod["seasonal_info"]) if fb_prod["seasonal_info"] in config.SEASONS else 0
            new_season = st.selectbox("Seasonal Context", config.SEASONS, index=s_idx)
            fb_strat = st.selectbox("Recalculation Strategy", config.PRICING_STRATEGIES, index=0)

        fb_notes = st.text_input("Market Event Notes", placeholder="e.g. Competitor flash sale -10%, stock replenished")
        append_ds = st.checkbox("Append observation to Module 1 training dataset (`processed_data.csv`)", value=True)
        submit_fb = st.form_submit_button("Submit Update & Recalculate", type="primary")

    if submit_fb:
        fb_out = feedback.process_market_feedback(
            product_id=fb_id,
            new_competitor_price=new_comp,
            new_sales_units=new_sales,
            new_available_stock=int(new_stock),
            new_discount_percentage=new_disc,
            new_seasonal_info=new_season,
            strategy=fb_strat,
            append_to_training_data=append_ds,
            notes=fb_notes,
        )
        st.session_state["last_fb_result"] = fb_out
        st.success(
            f"Market state updated for {fb_id} and price recommendation recalculated: "
            f"{currency}{fb_out['recommendation']['recommended_price']:,.2f} "
            f"({fb_out['recommendation']['pct_change']:+.1f}% vs current)."
        )

    if "last_fb_result" in st.session_state:
        res_fb = st.session_state["last_fb_result"]["recommendation"]
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("New AI Price", f"{currency}{res_fb['recommended_price']:,.2f}", f"{res_fb['pct_change']:+.1f}%")
        r2.metric("Recalculated Demand", f"{res_fb['predicted_demand']:.1f} units")
        r3.metric("Updated Est. Profit", f"{currency}{res_fb['estimated_profit']:,.2f}", f"{res_fb['profit_lift']:+,.2f}")
        r4.metric("Dataset Rows Synced", f"{st.session_state['last_fb_result']['dataset_rows'] or 'Not appended'}")
        st.info(res_fb["explanation"])

    st.divider()
    rc1, rc2 = st.columns(2)
    with rc1:
        if st.button("Simulate 5-SKU Market Shift", use_container_width=True):
            rng = np.random.default_rng()
            sample_skus = products_df.sample(n=min(5, len(products_df)), random_state=int(rng.integers(1, 9999)))
            for _, row in sample_skus.iterrows():
                comp_mult = float(rng.uniform(0.90, 1.12))
                sales_mult = float(rng.uniform(0.82, 1.25))
                stock_new = max(5, int(row["available_stock"] * rng.uniform(0.75, 1.20)))
                feedback.process_market_feedback(
                    product_id=row["product_id"],
                    new_competitor_price=round(float(row["competitor_price"]) * comp_mult, 2),
                    new_sales_units=round(float(row["product_demand"]) * sales_mult, 1),
                    new_available_stock=stock_new,
                    strategy=str(settings.get("default_strategy", "Profit Maximization")),
                    append_to_training_data=True,
                    notes="Simulated batch market update for demo.",
                )
            st.success("Simulated market changes across 5 SKUs, updated SQLite, logged feedback observations, and recalculated prices.")
            st.rerun()

    with rc2:
        if st.button("Retrain XGBoost Model", type="primary", use_container_width=True):
            with st.spinner("Retraining XGBoost on latest feedback-enriched dataset..."):
                retrained = feedback.retrain_model_with_feedback(
                    use_tuning=False,
                    use_monotone_constraints=bool(settings.get("use_monotone_constraints", True)),
                )
                st.cache_resource.clear()
                st.success(
                    f"Model retrained on {retrained['metrics']['dataset_rows']} observations! "
                    f"Updated Test R² = {retrained['metrics']['r2']:.4f}, RMSE = {retrained['metrics']['rmse']:.2f}."
                )

with tab_batch:
    b1, b2 = st.columns([2, 1])
    with b1:
        batch_strat = st.selectbox("Batch Optimization Strategy", config.PRICING_STRATEGIES, key="batch_strat")
    with b2:
        batch_cats = st.multiselect(
            "Categories",
            sorted(products_df["product_category"].unique().tolist()),
            default=sorted(products_df["product_category"].unique().tolist()),
            key="batch_cats",
        )

    sub_df = products_df[products_df["product_category"].isin(batch_cats)]
    if sub_df.empty:
        st.info("Select at least one category.")
    else:
        batch_opt = pricing_engine.optimize_portfolio(
            sub_df,
            strategy=batch_strat,
            settings=settings,
            model=model,
            artifacts=artifacts,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("SKUs Evaluated", len(batch_opt))
        m2.metric("Avg Price Delta", f"{batch_opt['pct_change'].mean():+.2f}%")
        m3.metric("Total Revenue Lift", f"{currency}{batch_opt['revenue_lift'].sum():+,.2f}")
        m4.metric("Total Profit Lift", f"{currency}{batch_opt['profit_lift'].sum():+,.2f}")

        st.dataframe(
            batch_opt[
                [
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
            ],
            use_container_width=True,
            height=380,
            hide_index=True,
        )

        ba1, ba2 = st.columns(2)
        with ba1:
            st.download_button(
                "Download Batch Optimization CSV",
                data=batch_opt.to_csv(index=False).encode("utf-8"),
                file_name=f"batch_optimization_{batch_strat.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with ba2:
            if st.button("Apply All Positive-Lift Batch Prices to Catalog", type="primary", use_container_width=True):
                to_apply = batch_opt[batch_opt["profit_lift"] > 0.01]
                for _, row in to_apply.iterrows():
                    feedback.apply_recommended_price(
                        product_id=row["product_id"],
                        recommendation=row.to_dict(),
                        trigger_source=f"Batch Apply ({batch_strat})",
                    )
                st.success(f"Applied {len(to_apply)} price updates to SQLite.")
                st.rerun()
