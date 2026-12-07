"""Page 2: Product Management & Catalog Administration."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

import config
from src import database, market_analytics, ui


ui.start_page(
    title="Product Catalog & Inventory Management",
    subtitle="Manage SKU pricing, costs, inventory, competitor benchmarks, ratings, and product limits in SQLite.",
    badge="SQLite Product Store",
    page_icon="📦",
)

products_df = database.get_all_products()
ui.render_synthetic_disclosure(products_df)
settings = database.get_settings()
currency = str(settings.get("currency_symbol", "$"))

tab_catalog, tab_add, tab_edit = st.tabs(
    ["Catalog Explorer", "Add New Product", "Edit / Delete Product"]
)

with tab_catalog:
    if products_df.empty:
        st.info("No products in catalog. Add a product in the next tab or seed sample data in Settings.")
    else:
        enriched = market_analytics.compute_competitor_positioning(products_df)
        f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1.0])
        with f1:
            search_q = st.text_input("Search by Product ID or Name", placeholder="e.g. PRD-1001 or Headphones")
        with f2:
            cat_filter = st.multiselect(
                "Category",
                sorted(enriched["product_category"].unique().tolist()),
                default=sorted(enriched["product_category"].unique().tolist()),
            )
        with f3:
            stock_filter = st.multiselect(
                "Inventory Status",
                ["Healthy", "Low Stock Risk", "Overstocked"],
                default=["Healthy", "Low Stock Risk", "Overstocked"],
            )
        with f4:
            view_mode = st.radio("View Mode", ["Visual Cards", "Data Table"], horizontal=True)

        view_df = enriched[
            enriched["product_category"].isin(cat_filter)
            & enriched["stock_status"].isin(stock_filter)
        ].copy()
        if search_q.strip():
            q = search_q.strip().lower()
            view_df = view_df[
                view_df["product_id"].str.lower().str.contains(q)
                | view_df["product_name"].str.lower().str.contains(q)
            ]

        c_left, c_right = st.columns([3, 1])
        with c_left:
            st.markdown(f"**Showing {len(view_df)} of {len(enriched)} catalog SKUs**")
        with c_right:
            st.download_button(
                "Export Catalog CSV",
                data=view_df[config.REQUIRED_COLUMNS].to_csv(index=False).encode("utf-8"),
                file_name="ecommerce_catalog_export.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if view_mode == "Visual Cards":
            max_cards = min(len(view_df), 24)
            if len(view_df) > 24:
                st.caption("Displaying top 24 matching SKUs in card view. Switch to Data Table to inspect all rows.")
            cards_df = view_df.head(max_cards).reset_index(drop=True)
            for idx in range(0, len(cards_df), 3):
                cols = st.columns(3)
                for offset in range(3):
                    if idx + offset >= len(cards_df):
                        break
                    row = cards_df.iloc[idx + offset].to_dict()
                    with cols[offset]:
                        with st.container(border=True):
                            img_path = ui.get_product_thumbnail(row)
                            st.image(img_path, use_container_width=True)
                            st.markdown(f"**{row['product_name']}**")
                            st.caption(f"{row['product_id']} · {row['product_category']} · {row['seasonal_info']}")
                            st.markdown(
                                f"""
                                <div class="prod-stat-grid">
                                    <div class="prod-stat-box">
                                        <div class="lbl">Selling Price</div>
                                        <div class="val">{currency}{row['current_price']:,.2f}</div>
                                        <div class="sub">Margin {row['current_margin_pct']:.1f}%</div>
                                    </div>
                                    <div class="prod-stat-box">
                                        <div class="lbl">Competitor</div>
                                        <div class="val">{currency}{row['competitor_price']:,.2f}</div>
                                        <div class="sub">{row['price_gap_pct']:+.1f}% gap</div>
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.caption(
                                f"Cost: {currency}{row['cost_price']:,.2f} | Stock: {int(row['available_stock'])} ({row['stock_status']}) | "
                                f"★ {row['customer_ratings']:.2f} | Disc: {row['discount_percentage']:.0f}%"
                            )
        else:
            st.dataframe(
                view_df[
                    [
                        "product_id",
                        "product_name",
                        "product_category",
                        "cost_price",
                        "current_price",
                        "competitor_price",
                        "current_margin_pct",
                        "product_demand",
                        "available_stock",
                        "stock_status",
                        "historical_sales",
                        "customer_ratings",
                        "discount_percentage",
                        "seasonal_info",
                        "historical_revenue",
                    ]
                ],
                use_container_width=True,
                height=480,
                hide_index=True,
            )

with tab_add:
    ui.section_header("Create New Product Record")
    with st.form("add_product_form", clear_on_submit=True):
        a1, a2, a3 = st.columns(3)
        with a1:
            next_num = 1001 + len(products_df)
            new_id = st.text_input("Product ID *", value=f"PRD-{next_num}")
            new_name = st.text_input("Product Name *", placeholder="e.g. ProSound Studio Earbuds")
            new_cat = st.selectbox("Product Category *", config.CATEGORIES)
            new_season = st.selectbox("Seasonal Information *", config.SEASONS)
        with a2:
            new_cost = st.number_input("Product Cost Price ($) *", min_value=0.10, value=35.0, step=1.0)
            new_price = st.number_input("Current Selling Price ($) *", min_value=0.50, value=79.99, step=1.0)
            new_comp = st.number_input("Competitor Price ($) *", min_value=0.50, value=84.99, step=1.0)
            new_disc = st.slider("Discount Percentage (%)", min_value=0.0, max_value=75.0, value=10.0, step=1.0)
        with a3:
            new_stock = st.number_input("Available Stock (Units) *", min_value=0, value=120, step=5)
            new_hist_sales = st.number_input("Historical Sales (Units) *", min_value=0.0, value=95.0, step=5.0)
            new_demand = st.number_input("Observed / Baseline Demand (Units) *", min_value=0.0, value=102.0, step=5.0)
            new_rating = st.slider("Customer Ratings *", min_value=1.0, max_value=5.0, value=4.4, step=0.05)

        b1, b2, b3 = st.columns(3)
        with b1:
            new_hist_rev = st.number_input("Historical Revenue ($)", min_value=0.0, value=7500.0, step=50.0)
        with b2:
            new_min_limit = st.number_input("Custom Min Price Limit (0 = Global)", min_value=0.0, value=0.0, step=1.0)
        with b3:
            new_max_limit = st.number_input("Custom Max Price Limit (0 = Global)", min_value=0.0, value=0.0, step=10.0)

        submitted = st.form_submit_button("Add Product to Catalog", type="primary")
        if submitted:
            pid = new_id.strip()
            pname = new_name.strip()
            if not pid or not pname:
                st.error("Product ID and Product Name are required.")
            elif not products_df.empty and pid in set(products_df["product_id"].astype(str)):
                st.error(f"Product ID '{pid}' already exists. Use Edit Product to modify it.")
            elif new_price <= new_cost:
                st.warning("Note: Current Selling Price is at or below Cost Price. Saving record, but margin guardrails will adjust recommendations upward.")
                database.upsert_product(
                    {
                        "product_id": pid,
                        "product_name": pname,
                        "product_category": new_cat,
                        "cost_price": new_cost,
                        "current_price": new_price,
                        "competitor_price": new_comp,
                        "product_demand": new_demand,
                        "available_stock": int(new_stock),
                        "historical_sales": new_hist_sales,
                        "customer_ratings": new_rating,
                        "discount_percentage": new_disc,
                        "seasonal_info": new_season,
                        "historical_revenue": new_hist_rev,
                        "min_price_limit": new_min_limit if new_min_limit > 0 else None,
                        "max_price_limit": new_max_limit if new_max_limit > 0 else None,
                        "is_synthetic": 0,
                    }
                )
                st.success(f"Added product '{pname}' ({pid}) to SQLite.")
                st.rerun()
            else:
                database.upsert_product(
                    {
                        "product_id": pid,
                        "product_name": pname,
                        "product_category": new_cat,
                        "cost_price": new_cost,
                        "current_price": new_price,
                        "competitor_price": new_comp,
                        "product_demand": new_demand,
                        "available_stock": int(new_stock),
                        "historical_sales": new_hist_sales,
                        "customer_ratings": new_rating,
                        "discount_percentage": new_disc,
                        "seasonal_info": new_season,
                        "historical_revenue": new_hist_rev,
                        "min_price_limit": new_min_limit if new_min_limit > 0 else None,
                        "max_price_limit": new_max_limit if new_max_limit > 0 else None,
                        "is_synthetic": 0,
                    }
                )
                st.success(f"Successfully added '{pname}' ({pid}) to SQLite catalog.")
                st.rerun()

with tab_edit:
    if products_df.empty:
        st.info("No products available to edit.")
    else:
        options = {
            f"{row['product_id']} — {row['product_name']}": row["product_id"]
            for _, row in products_df.iterrows()
        }
        chosen_label = st.selectbox("Select Product to Edit or Delete", list(options.keys()))
        chosen_id = options[chosen_label]
        prod = database.get_product_by_id(chosen_id)

        if prod:
            col_img, col_form = st.columns([1, 3])
            with col_img:
                st.image(ui.get_product_thumbnail(prod), use_container_width=True)
                st.caption(f"Last updated: {prod['updated_at']}")
                st.caption("Source: Synthetic Demo" if prod.get("is_synthetic", 1) == 1 else "Source: User / Custom")

            with col_form:
                with st.form("edit_product_form"):
                    e1, e2, e3 = st.columns(3)
                    with e1:
                        ed_name = st.text_input("Product Name", value=str(prod["product_name"]))
                        cat_idx = config.CATEGORIES.index(prod["product_category"]) if prod["product_category"] in config.CATEGORIES else 0
                        ed_cat = st.selectbox("Category", config.CATEGORIES, index=cat_idx)
                        sea_idx = config.SEASONS.index(prod["seasonal_info"]) if prod["seasonal_info"] in config.SEASONS else 0
                        ed_season = st.selectbox("Seasonal Info", config.SEASONS, index=sea_idx)
                    with e2:
                        ed_cost = st.number_input("Cost Price ($)", min_value=0.10, value=float(prod["cost_price"]), step=1.0)
                        ed_price = st.number_input("Current Selling Price ($)", min_value=0.10, value=float(prod["current_price"]), step=1.0)
                        ed_comp = st.number_input("Competitor Price ($)", min_value=0.10, value=float(prod["competitor_price"]), step=1.0)
                    with e3:
                        ed_stock = st.number_input("Available Stock", min_value=0, value=int(prod["available_stock"]), step=5)
                        ed_sales = st.number_input("Historical Sales", min_value=0.0, value=float(prod["historical_sales"]), step=5.0)
                        ed_demand = st.number_input("Product Demand", min_value=0.0, value=float(prod["product_demand"]), step=5.0)

                    f1, f2, f3 = st.columns(3)
                    with f1:
                        ed_rating = st.slider("Customer Ratings", 1.0, 5.0, float(prod["customer_ratings"]), 0.05)
                    with f2:
                        ed_disc = st.slider("Discount (%)", 0.0, 75.0, float(prod["discount_percentage"]), 1.0)
                    with f3:
                        ed_rev = st.number_input("Historical Revenue ($)", min_value=0.0, value=float(prod["historical_revenue"]), step=50.0)

                    g1, g2 = st.columns(2)
                    with g1:
                        ed_min_lim = st.number_input(
                            "Product Min Price Limit (0 = None)",
                            min_value=0.0,
                            value=float(prod["min_price_limit"]) if prod.get("min_price_limit") else 0.0,
                            step=1.0,
                        )
                    with g2:
                        ed_max_lim = st.number_input(
                            "Product Max Price Limit (0 = None)",
                            min_value=0.0,
                            value=float(prod["max_price_limit"]) if prod.get("max_price_limit") else 0.0,
                            step=10.0,
                        )

                    save_btn = st.form_submit_button("Save Product Updates", type="primary")
                    if save_btn:
                        old_price = float(prod["current_price"])
                        updated = {
                            "product_id": chosen_id,
                            "product_name": ed_name.strip() or prod["product_name"],
                            "product_category": ed_cat,
                            "cost_price": ed_cost,
                            "current_price": ed_price,
                            "competitor_price": ed_comp,
                            "product_demand": ed_demand,
                            "available_stock": int(ed_stock),
                            "historical_sales": ed_sales,
                            "customer_ratings": ed_rating,
                            "discount_percentage": ed_disc,
                            "seasonal_info": ed_season,
                            "historical_revenue": ed_rev,
                            "min_price_limit": ed_min_lim if ed_min_lim > 0 else None,
                            "max_price_limit": ed_max_lim if ed_max_lim > 0 else None,
                            "is_synthetic": prod.get("is_synthetic", 1),
                        }
                        database.upsert_product(updated)
                        database.log_price_change(
                            {
                                "product_id": chosen_id,
                                "old_price": old_price,
                                "new_price": ed_price,
                                "old_competitor_price": float(prod["competitor_price"]),
                                "new_competitor_price": ed_comp,
                                "old_stock": int(prod["available_stock"]),
                                "new_stock": int(ed_stock),
                                "trigger_source": "Product Management Edit",
                                "notes": "Catalog attributes updated manually.",
                            }
                        )
                        st.success(f"Updated '{updated['product_name']}' ({chosen_id}).")
                        st.rerun()

            st.divider()
            del_col1, del_col2 = st.columns([3, 1])
            with del_col1:
                confirm_del = st.checkbox(f"Confirm permanent deletion of {chosen_id} ({prod['product_name']})")
            with del_col2:
                if st.button("Delete Product", type="secondary", disabled=not confirm_del, use_container_width=True):
                    database.delete_product(chosen_id)
                    st.success(f"Deleted {chosen_id} from catalog.")
                    st.rerun()
