# PricePulse AI — Intelligent Dynamic Pricing Framework for E-Commerce Products

An end-to-end **AI-powered E-Commerce Dynamic Pricing System** built with **Python**, **XGBoost**, **Scikit-learn**, **SHAP**, **Plotly**, **SQLite**, and **Streamlit**.

Rather than fabricating optimal-price labels, the platform trains an **XGBoost Regressor** (with optional economic monotonic constraints) on cleaned product & market analytics to predict **price-elastic product demand**, then runs a constrained **Dynamic Price Optimization Engine** across three distinct pricing strategies while strictly enforcing minimum profit margin and administrator price limits.

---

## Architecture Overview (Three Modules + Feedback Loop)

1. **Module 1 — Product Data Collection & Preprocessing (`src/data_collection.py`, `src/preprocessing.py`)**
   - Manages 13 core e-commerce attributes (`product_id`, `product_name`, `product_category`, `cost_price`, `current_price`, `competitor_price`, `product_demand`, `available_stock`, `historical_sales`, `customer_ratings`, `discount_percentage`, `seasonal_info`, `historical_revenue`).
   - Supports custom CSV upload with column alias normalization, realistic synthetic e-commerce dataset generation (clearly disclosed as synthetic), and cleaned dataset download.
   - Implements missing-value imputation, exact/SKU duplicate removal, invalid data remediation, IQR/Z-score outlier detection, consistency checks, feature engineering (price ratios, margin metrics, effective discount prices, stock coverage, seasonal multipliers), categorical one-hot encoding, numerical scaling, and stratified train/test splitting.

2. **Module 2 — Machine Learning Model Development (`src/train_model.py`, `src/prediction.py`)**
   - Trains an **XGBoost Regressor** (`models/xgboost_model.json`) to forecast `product_demand` with configurable hyperparameters, `RandomizedSearchCV` hyperparameter optimization, K-fold cross-validation, and optional economic monotonic constraints.
   - Evaluates model performance with **MAE**, **MSE**, **RMSE**, **R²**, and **MAPE**, plus XGBoost feature importance and **SHAP (`TreeExplainer`)** global and local attributions.

3. **Module 3 — Dynamic Price Optimization, Analytics & Feedback (`src/pricing_engine.py`, `src/market_analytics.py`, `src/feedback.py`)**
   - Optimizes prices across a candidate price grid using vectorized XGBoost demand predictions under **three pricing strategies**:
     - **Competitive Pricing**
     - **Profit Maximization**
     - **Demand-Based Pricing**
   - Strictly enforces minimum profit margin floors, global admin min/max limits, per-SKU overrides, and maximum single-step price changes.
   - **Continuous Market Feedback Loop (Module 3 → Module 1 & Module 2)**: Accepts updated competitor prices, new sales units, inventory changes, and promotional shifts; logs changes in SQLite (`database/ecommerce.db`); appends observations to `data/processed_data.csv`; recalculates recommendations immediately; and supports one-click XGBoost retraining.

---

## Project Structure

```text
ecommerce_dynamic_pricing/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .streamlit/config.toml
├── assets/
│   ├── logo.png
│   ├── style.css
│   └── products/*.png
├── data/
│   ├── sample_products.csv
│   └── processed_data.csv
├── models/
│   ├── xgboost_model.json
│   ├── model_artifacts.joblib
│   └── model_metadata.json
├── database/
│   └── ecommerce.db
├── src/
│   ├── assets_generator.py
│   ├── bootstrap.py
│   ├── data_collection.py
│   ├── database.py
│   ├── feedback.py
│   ├── market_analytics.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── pricing_engine.py
│   ├── train_model.py
│   └── ui.py
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Product_Management.py
│   ├── 3_Data_Preprocessing.py
│   ├── 4_Model_Training.py
│   ├── 5_Price_Prediction.py
│   ├── 6_Price_Optimization.py
│   ├── 7_Market_Analytics.py
│   ├── 8_Competitor_Analysis.py
│   ├── 9_Prediction_History.py
│   ├── 10_Model_Performance.py
│   └── 11_Settings.py
└── tests/
    └── test_end_to_end.py
```

---

## Local Installation & Execution

### 1. Create a Virtual Environment & Install Dependencies
```bash
git clone <your-repo-url>
cd ecommerce_dynamic_pricing
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Application
```bash
streamlit run app.py
```
> **Zero-Config Startup:** On first launch, `src/bootstrap.py` automatically verifies and generates any missing sample data (`data/sample_products.csv`), cleaned training data (`data/processed_data.csv`), SQLite database (`database/ecommerce.db`), local product PNG assets, and the trained XGBoost model (`models/xgboost_model.json`).

### 3. Retrain the XGBoost Model (Optional CLI or In-App)
You can retrain or run hyperparameter optimization anytime inside **Page 4 (XGBoost Model Training)** or **Page 6 (Market Feedback & Retraining)**, or via Python:
```bash
python -c "from src import bootstrap; print(bootstrap.ensure_initialized())"
```

### 4. Run Automated Tests
```bash
pytest -v
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository (`ecommerce_dynamic_pricing/`) to GitHub (`.gitignore` excludes `.venv/`, `__pycache__/`, etc., while keeping `requirements.txt`, `app.py`, `src/`, `pages/`, `assets/`, `data/`, and `models/`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Community Cloud installs packages from `requirements.txt` and launches the 11-page platform automatically.

---

## Synthetic Data Notice

When real merchant datasets are not uploaded, the application uses realistic synthetic e-commerce data generated by `src/data_collection.py` for demonstration and testing. All synthetic records are explicitly labeled in the UI and database (`is_synthetic = 1`).
