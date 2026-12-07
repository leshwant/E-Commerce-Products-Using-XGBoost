"""Page 9: Prediction History & Price Change Audit Logs."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import plotly.graph_objects as go
import streamlit as st

import config
from src import database, ui


ui.start_page(
    title="Prediction History & Price Change Audit",
    subtitle="Inspect historical AI pricing recommendations, applied price updates, and market feedback events stored in SQLite.",
    badge="SQLite Audit Trail",
    page_icon="📜",
)

pred_df = database.get_prediction_history(limit=1000)
audit_df = database.get_price_change_history(limit=1000)
settings = database.get_settings()
currency = str(settings.get("currency_symbol", "$"))

k1, k2, k3, k4 = st.columns(4)
with k1:
    ui.render_kpi_card("Predictions", f"{len(pred_df):,}", "Stored in SQLite", "neutral", "blue")
with k2:
    applied_cnt = int((pred_df["applied"] == 1).sum()) if not pred_df.empty else 0
    ui.render_kpi_card("Applied Prices", f"{applied_cnt:,}", "Committed to catalog", "positive", "emerald")
with k3:
    avg_chg = float(pred_df["pct_change"].mean()) if not pred_df.empty else 0.0
    ui.render_kpi_card("Avg Shift", f"{avg_chg:+.2f}%", "Across logged queries", "neutral", "cyan")
with k4:
    ui.render_kpi_card("Audit Events", f"{len(audit_df):,}", "Price & market updates", "neutral", "amber")

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

tab_pred, tab_audit = st.tabs(["Prediction History", "Price Audit Log"])

with tab_pred:
    if pred_df.empty:
        st.info("No prediction records logged yet. Run predictions or optimizations to populate history.")
    else:
        f1, f2, f3 = st.columns([1.4, 1.4, 1.0])
        with f1:
            prod_ids = ["All Products"] + sorted(pred_df["product_id"].unique().tolist())
            sel_pid = st.selectbox("Filter by Product ID", prod_ids)
        with f2:
            strat_opts = ["All Strategies"] + sorted(pred_df["strategy"].unique().tolist())
            sel_strat = st.selectbox("Filter by Strategy", strat_opts)
        with f3:
            app_filter = st.selectbox("Application Status", ["All", "Applied Only", "Not Applied"])

        view = pred_df.copy()
        if sel_pid != "All Products":
            view = view[view["product_id"] == sel_pid]
        if sel_strat != "All Strategies":
            view = view[view["strategy"] == sel_strat]
        if app_filter == "Applied Only":
            view = view[view["applied"] == 1]
        elif app_filter == "Not Applied":
            view = view[view["applied"] == 0]

        if sel_pid != "All Products" and len(view) >= 1:
            chrono = view.sort_values("id", ascending=True)
            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Scatter(
                    x=list(range(1, len(chrono) + 1)),
                    y=chrono["current_price"],
                    mode="lines+markers",
                    name="Baseline Price",
                    line=dict(color=ui.PLOTLY_COLORS["slate"], width=2),
                )
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=list(range(1, len(chrono) + 1)),
                    y=chrono["recommended_price"],
                    mode="lines+markers",
                    name="AI Recommended Price",
                    line=dict(color=ui.PLOTLY_COLORS["blue"], width=3),
                )
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=list(range(1, len(chrono) + 1)),
                    y=chrono["competitor_price"],
                    mode="lines+markers",
                    name="Competitor Price",
                    line=dict(color=ui.PLOTLY_COLORS["amber"], width=2, dash="dot"),
                )
            )
            ui.style_plotly_chart(
                fig_hist,
                title=f"Price Recommendation Trajectory for {sel_pid}",
                height=340,
                xaxis_title="Chronological Event Sequence",
                yaxis_title=f"Price ({currency})",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        d1, d2 = st.columns([3, 1])
        with d1:
            st.markdown(f"**Displaying {len(view)} prediction records**")
        with d2:
            st.download_button(
                "Export History CSV",
                data=view.to_csv(index=False).encode("utf-8"),
                file_name="prediction_history_export.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(view, use_container_width=True, height=400, hide_index=True)

with tab_audit:
    if audit_df.empty:
        st.info("No price change or market feedback events recorded yet.")
    else:
        a1, a2 = st.columns([3, 1])
        with a1:
            st.markdown(f"**Displaying {len(audit_df)} catalog & market audit events**")
        with a2:
            st.download_button(
                "Export Audit CSV",
                data=audit_df.to_csv(index=False).encode("utf-8"),
                file_name="price_change_audit_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.dataframe(audit_df, use_container_width=True, height=420, hide_index=True)
