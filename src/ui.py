"""Shared UI components, dark-navy/white theme helpers, KPI cards, and Plotly styling."""

import html
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

import config
from src import assets_generator, bootstrap, database, prediction


PLOTLY_COLORS = {
    "navy": "#0B1528",
    "navy_mid": "#1B365D",
    "blue": "#2563EB",
    "cyan": "#0EA5E9",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#EF4444",
    "slate": "#64748B",
}


def inject_custom_css() -> None:
    """Load custom CSS stylesheet into the Streamlit page."""
    if config.STYLE_PATH.exists():
        css = config.STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def ensure_runtime_ready() -> None:
    """Initialize DB, assets, sample data, and baseline XGBoost model once per session."""
    if not st.session_state.get("_bootstrapped", False) or not prediction.model_files_ready():
        bootstrap.ensure_initialized()
        st.session_state["_bootstrapped"] = True


@st.cache_resource(show_spinner=False)
def _load_model_by_mtime(model_mtime: float, artifacts_mtime: float):
    """Load XGBoost model & artifacts cached by file modification timestamps."""
    _ = (model_mtime, artifacts_mtime)
    return prediction.load_trained_pipeline()


def get_active_pipeline():
    """Return the active (model, artifacts) pair, auto-invalidating when retrained."""
    ensure_runtime_ready()
    m_mtime = config.MODEL_PATH.stat().st_mtime if config.MODEL_PATH.exists() else 0.0
    a_mtime = (
        config.MODEL_ARTIFACTS_PATH.stat().st_mtime
        if config.MODEL_ARTIFACTS_PATH.exists()
        else 0.0
    )
    return _load_model_by_mtime(m_mtime, a_mtime)


def get_model_metadata() -> dict[str, Any]:
    """Read saved model metadata JSON if present."""
    if config.MODEL_METADATA_PATH.exists():
        try:
            return json.loads(config.MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def render_sidebar_brand() -> None:
    """Render the dark-navy SaaS brand header and live system telemetry in the sidebar."""
    ensure_runtime_ready()
    with st.sidebar:
        col_logo, col_text = st.columns([1, 3])
        with col_logo:
            if config.LOGO_PATH.exists():
                st.image(str(config.LOGO_PATH), width=52)
        with col_text:
            st.markdown(
                f"""
                <div style="padding-top:2px;">
                    <div style="font-size:1.12rem;font-weight:800;color:#FFFFFF;line-height:1.15;">{config.APP_NAME}</div>
                    <div style="font-size:0.74rem;color:#93C5FD;margin-top:2px;">XGBoost Pricing Engine</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        settings = database.get_settings()
        meta = get_model_metadata()
        metrics = meta.get("metrics", {})
        products_df = database.get_all_products()
        r2_val = metrics.get("r2")
        r2_str = f"{r2_val:.3f}" if isinstance(r2_val, (int, float)) else "N/A"

        st.markdown(
            f"""
            <div class="sidebar-footer">
                <div style="font-weight:700;color:#FFFFFF;margin-bottom:6px;">System Status</div>
                <div>Catalog SKUs: <strong>{len(products_df)}</strong></div>
                <div>Model R²: <strong>{r2_str}</strong></div>
                <div>Min Margin Guardrail: <strong>{settings.get('min_profit_margin_pct', 15.0):.1f}%</strong></div>
                <div>Default Strategy: <strong>{html.escape(str(settings.get('default_strategy', 'Profit Maximization')))}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def start_page(
    title: str,
    subtitle: str,
    badge: str = "XGBoost Demand & Price Intelligence",
    page_icon: str = "📊",
) -> None:
    """Configure page (if standalone), ensure initialization, inject CSS, and render hero banner."""
    if not st.session_state.get("_nav_managed", False):
        st.set_page_config(
            page_title=f"{title} · {config.APP_NAME}",
            page_icon=page_icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )
        inject_custom_css()
        render_sidebar_brand()

    ensure_runtime_ready()
    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <h1>{html.escape(title)}</h1>
                <p>{html.escape(subtitle)}</p>
            </div>
            <div class="hero-badge">{html.escape(badge)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str = "",
    delta_tone: str = "neutral",
    accent: str = "blue",
) -> None:
    """Render a crisp white SaaS KPI metric card."""
    delta_html = (
        f'<div class="kpi-delta {delta_tone}">{html.escape(delta)}</div>' if delta else ""
    )
    st.markdown(
        f"""
        <div class="kpi-card accent-{accent}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_synthetic_disclosure(products_df=None) -> None:
    """Clearly disclose synthetic demonstration data when active in the catalog/dataset."""
    if products_df is not None and not products_df.empty and "is_synthetic" in products_df.columns:
        synth_count = int((products_df["is_synthetic"] == 1).sum())
        total = len(products_df)
        if synth_count == 0:
            return
        msg = (
            f"<strong>Synthetic Demonstration Data Active:</strong> {synth_count} of {total} catalog "
            "records use realistic synthetic e-commerce pricing data generated for demonstration. "
            "Upload your own CSV in <em>Data Collection & Preprocessing</em> or add live products in "
            "<em>Product Management</em> anytime."
        )
    else:
        msg = (
            "<strong>Synthetic Demonstration Dataset:</strong> Realistic synthetic e-commerce data is used "
            "for demonstration when live store APIs/datasets are unavailable."
        )
    st.markdown(f'<div class="synthetic-notice">{msg}</div>', unsafe_allow_html=True)


def style_plotly_chart(
    fig: go.Figure,
    title: str = "",
    height: int = 430,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
) -> go.Figure:
    """Apply consistent dark-navy and white commercial SaaS theme to Plotly figures."""
    top_margin = 90 if title else 48
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color="#0B1528", family="Inter, sans-serif"),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            yref="container",
        ),
        height=height,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", family="Inter, sans-serif", size=12),
        margin=dict(l=54, r=24, t=top_margin, b=52),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            title_text="",
            bgcolor="rgba(255,255,255,0.9)",
            font=dict(size=11),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#F1F5F9",
        zeroline=False,
        linecolor="#CBD5E1",
        title_text=xaxis_title,
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        zeroline=False,
        linecolor="#CBD5E1",
        title_text=yaxis_title,
        automargin=True,
    )
    return fig


def section_header(title: str) -> None:
    """Render a clean styled section header bar."""
    st.markdown(f'<div class="section-header-bar">{html.escape(title)}</div>', unsafe_allow_html=True)


def get_product_thumbnail(product: dict[str, Any]) -> str:
    """Return local PNG product thumbnail path for a product record."""
    return assets_generator.get_product_image_path(
        category=str(product.get("product_category", "Accessories")),
        custom_path=product.get("image_path"),
    )
