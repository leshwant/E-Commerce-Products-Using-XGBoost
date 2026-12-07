"""Central configuration and schema constants for the E-Commerce Dynamic Pricing Framework."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_PATH = DATA_DIR / "sample_products.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_data.csv"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "xgboost_model.json"
MODEL_ARTIFACTS_PATH = MODELS_DIR / "model_artifacts.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "ecommerce.db"

ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
STYLE_PATH = ASSETS_DIR / "style.css"
PRODUCT_IMAGES_DIR = ASSETS_DIR / "products"

APP_NAME = "PricePulse AI"
APP_SUBTITLE = "Intelligent Dynamic Pricing Framework · XGBoost Market Analytics"

REQUIRED_COLUMNS = [
    "product_id",
    "product_name",
    "product_category",
    "cost_price",
    "current_price",
    "competitor_price",
    "product_demand",
    "available_stock",
    "historical_sales",
    "customer_ratings",
    "discount_percentage",
    "seasonal_info",
    "historical_revenue",
]

NUMERIC_COLUMNS = [
    "cost_price",
    "current_price",
    "competitor_price",
    "product_demand",
    "available_stock",
    "historical_sales",
    "customer_ratings",
    "discount_percentage",
    "historical_revenue",
]

CATEGORICAL_COLUMNS = [
    "product_category",
    "seasonal_info",
]

COLUMN_DISPLAY_NAMES = {
    "product_id": "Product ID",
    "product_name": "Product Name",
    "product_category": "Product Category",
    "cost_price": "Product Cost Price",
    "current_price": "Current Selling Price",
    "competitor_price": "Competitor Price",
    "product_demand": "Product Demand",
    "available_stock": "Available Stock",
    "historical_sales": "Historical Sales",
    "customer_ratings": "Customer Ratings",
    "discount_percentage": "Discount Percentage",
    "seasonal_info": "Seasonal Information",
    "historical_revenue": "Historical Revenue",
}

COLUMN_ALIASES = {
    "product id": "product_id",
    "sku": "product_id",
    "id": "product_id",
    "product name": "product_name",
    "name": "product_name",
    "title": "product_name",
    "product category": "product_category",
    "category": "product_category",
    "product cost price": "cost_price",
    "cost": "cost_price",
    "unit cost": "cost_price",
    "current selling price": "current_price",
    "selling price": "current_price",
    "price": "current_price",
    "competitor price": "competitor_price",
    "comp price": "competitor_price",
    "product demand": "product_demand",
    "demand": "product_demand",
    "available stock": "available_stock",
    "stock": "available_stock",
    "inventory": "available_stock",
    "historical sales": "historical_sales",
    "past sales": "historical_sales",
    "sales": "historical_sales",
    "customer ratings": "customer_ratings",
    "rating": "customer_ratings",
    "ratings": "customer_ratings",
    "discount percentage": "discount_percentage",
    "discount": "discount_percentage",
    "discount_pct": "discount_percentage",
    "seasonal information": "seasonal_info",
    "season": "seasonal_info",
    "seasonality": "seasonal_info",
    "historical revenue": "historical_revenue",
    "revenue": "historical_revenue",
}

CATEGORIES = [
    "Electronics",
    "Fashion & Apparel",
    "Home & Kitchen",
    "Beauty & Personal Care",
    "Sports & Fitness",
    "Accessories",
]

SEASONS = [
    "Regular",
    "Summer Sale",
    "Back to School",
    "Festive Peak",
    "Black Friday",
    "Holiday Season",
]

SEASON_MULTIPLIER_MAP = {
    "Regular": 1.00,
    "Summer Sale": 1.15,
    "Back to School": 1.12,
    "Festive Peak": 1.28,
    "Black Friday": 1.38,
    "Holiday Season": 1.32,
}

CATEGORY_ELASTICITY_MAP = {
    "Electronics": -1.75,
    "Fashion & Apparel": -2.10,
    "Home & Kitchen": -1.55,
    "Beauty & Personal Care": -1.65,
    "Sports & Fitness": -1.85,
    "Accessories": -2.25,
}

PRICING_STRATEGIES = [
    "Profit Maximization",
    "Competitive Pricing",
    "Demand-Based Pricing",
]

DEFAULT_SETTINGS = {
    "min_profit_margin_pct": 15.0,
    "global_min_price": 5.0,
    "global_max_price": 5000.0,
    "max_price_change_pct": 35.0,
    "default_strategy": "Profit Maximization",
    "competitive_undercut_pct": 2.5,
    "demand_surge_threshold": 1.20,
    "demand_soft_threshold": 0.85,
    "use_monotone_constraints": True,
    "price_grid_steps": 80,
    "currency_symbol": "$",
}
