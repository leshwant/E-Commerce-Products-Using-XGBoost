"""Main Streamlit entry point for the PricePulse AI E-Commerce Dynamic Pricing Framework."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

import config
from src import ui


st.set_page_config(
    page_title=f"{config.APP_NAME} · Dynamic Pricing Intelligence",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state["_nav_managed"] = True
ui.inject_custom_css()
ui.ensure_runtime_ready()
ui.render_sidebar_brand()

pages = {
    "Command Center": [
        st.Page("pages/1_Dashboard.py", title="Home / AI Dashboard", icon="🏠", default=True),
        st.Page("pages/2_Product_Management.py", title="Product Management", icon="📦"),
    ],
    "Data & ML Pipeline": [
        st.Page("pages/3_Data_Preprocessing.py", title="Data Collection & Preprocessing", icon="🧹"),
        st.Page("pages/4_Model_Training.py", title="XGBoost Model Training", icon="🧠"),
        st.Page("pages/10_Model_Performance.py", title="Model Performance", icon="📈"),
    ],
    "Pricing & Market Intelligence": [
        st.Page("pages/5_Price_Prediction.py", title="Price Prediction", icon="🔮"),
        st.Page("pages/6_Price_Optimization.py", title="Dynamic Price Optimization", icon="⚡"),
        st.Page("pages/7_Market_Analytics.py", title="Market Analytics", icon="📊"),
        st.Page("pages/8_Competitor_Analysis.py", title="Competitor Analysis", icon="⚔️"),
    ],
    "Audit & Configuration": [
        st.Page("pages/9_Prediction_History.py", title="Prediction History", icon="📜"),
        st.Page("pages/11_Settings.py", title="Settings", icon="⚙️"),
    ],
}

pg = st.navigation(pages)
pg.run()
