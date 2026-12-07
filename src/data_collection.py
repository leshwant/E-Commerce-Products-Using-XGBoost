"""Module 1.1 & 1.4: E-Commerce data collection, synthetic dataset generation, and CSV ingestion."""

from pathlib import Path
from typing import Any, IO

import numpy as np
import pandas as pd

import config


PRODUCT_TEMPLATES: list[tuple[str, str, float, float, float]] = [
    # (name, category, base_cost, typical_markup, base_velocity)
    ("AeroSound ANC Wireless Headphones", "Electronics", 68.0, 1.95, 85.0),
    ("UltraView 27in 4K IPS Monitor", "Electronics", 195.0, 1.68, 46.0),
    ("HyperCharge 100W GaN Station", "Electronics", 24.0, 2.05, 130.0),
    ("Lumina RGB Mechanical Keyboard", "Electronics", 44.0, 1.90, 92.0),
    ("StudioMic USB-C Condenser", "Electronics", 38.0, 1.95, 78.0),
    ("PulseTab Pro 11in Tablet", "Electronics", 240.0, 1.58, 42.0),
    ("Merino Wool Crewneck Sweater", "Fashion & Apparel", 32.0, 2.20, 112.0),
    ("Nordic Trail Waterproof Jacket", "Fashion & Apparel", 54.0, 2.15, 76.0),
    ("UrbanSlim Selvedge Denim", "Fashion & Apparel", 29.0, 2.25, 124.0),
    ("CloudKnit Performance Hoodie", "Fashion & Apparel", 26.0, 2.10, 138.0),
    ("Classic Leather Chelsea Boots", "Fashion & Apparel", 62.0, 2.05, 68.0),
    ("Linen Breeze Tailored Blazer", "Fashion & Apparel", 48.0, 2.18, 72.0),
    ("BaristaPro Espresso Machine", "Home & Kitchen", 165.0, 1.75, 52.0),
    ("PureAir HEPA Smart Purifier", "Home & Kitchen", 78.0, 1.85, 74.0),
    ("NordicCast Dutch Oven 5QT", "Home & Kitchen", 42.0, 2.05, 88.0),
    ("Precision Brew Pour-Over Kettle", "Home & Kitchen", 28.0, 2.00, 108.0),
    ("ChefEdge Damascus Knife Set", "Home & Kitchen", 58.0, 1.95, 66.0),
    ("SilentSpin Countertop Blender", "Home & Kitchen", 49.0, 1.88, 84.0),
    ("HydraGlow Vitamin C Serum", "Beauty & Personal Care", 11.5, 2.60, 165.0),
    ("Peptide Barrier Repair Cream", "Beauty & Personal Care", 14.0, 2.50, 148.0),
    ("Botanical Scalp Revival Oil", "Beauty & Personal Care", 10.0, 2.45, 152.0),
    ("SilkTouch Ionic Hair Dryer", "Beauty & Personal Care", 46.0, 2.05, 79.0),
    ("Mineral Sheer SPF 50 Fluid", "Beauty & Personal Care", 9.5, 2.40, 175.0),
    ("NightRenew Retinol Elixir", "Beauty & Personal Care", 16.0, 2.55, 132.0),
    ("StrideMax Carbon Running Shoes", "Sports & Fitness", 56.0, 2.10, 96.0),
    ("FlexGrip Adjustable Dumbbells", "Sports & Fitness", 88.0, 1.78, 58.0),
    ("AeroMat Alignment Yoga Mat", "Sports & Fitness", 18.0, 2.20, 142.0),
    ("HydraFlask Insulated 32oz", "Sports & Fitness", 12.0, 2.35, 185.0),
    ("PulseBand Smart Fitness Tracker", "Sports & Fitness", 36.0, 2.00, 114.0),
    ("Velocity Weighted Jump Rope", "Sports & Fitness", 11.0, 2.25, 158.0),
    ("Chronos Minimalist Steel Watch", "Accessories", 45.0, 2.25, 86.0),
    ("Nomad RFID Leather Wallet", "Accessories", 15.0, 2.45, 168.0),
    ("TechSling Modular Crossbody", "Accessories", 22.0, 2.20, 134.0),
    ("PolarShade Polarized Sunglasses", "Accessories", 19.0, 2.35, 146.0),
    ("MagMount Aluminum Laptop Stand", "Accessories", 17.5, 2.15, 154.0),
    ("TravelCube Compression 6-Pack", "Accessories", 13.0, 2.30, 172.0),
]

VARIANT_SUFFIXES = [
    "",
    "Pro",
    "SE",
    "Gen 2",
    "Lite",
    "Plus",
    "Studio",
    "Eco",
    "Max",
    "Core",
    "2026 Edition",
    "Prime",
    "Select",
    "Air",
    "Ultra",
    "Classic",
    "Compact",
]


def _simulate_demand(
    category: str,
    cost_price: float,
    current_price: float,
    competitor_price: float,
    historical_sales: float,
    customer_ratings: float,
    discount_percentage: float,
    seasonal_info: str,
    available_stock: int,
    rng: np.random.Generator,
) -> float:
    """Compute realistic price-elastic product demand with competitor and seasonal effects."""
    elasticity = abs(config.CATEGORY_ELASTICITY_MAP.get(category, -1.85))
    season_mult = config.SEASON_MULTIPLIER_MAP.get(seasonal_info, 1.0)

    # Anchor reference price anchored to competitor price
    price_ratio = np.clip(competitor_price / max(current_price, 1.0), 0.45, 1.85)
    # Cross-price + own-price elasticity curve
    price_effect = price_ratio ** (elasticity + 0.55)

    # Discount lifts demand but saturates at high discounts
    discount_effect = 1.0 + 0.011 * discount_percentage - 0.00008 * (discount_percentage ** 2)

    # Rating boost (4.5+ converts noticeably better than 3.3)
    rating_effect = 0.68 + 0.16 * (customer_ratings - 3.0)

    # Stock visibility factor (very low stock slightly throttles conversion due to size/color stockouts)
    stock_factor = 0.88 if available_stock < 25 else (1.03 if available_stock > 180 else 1.0)

    # Cost-tier subtle affordability dampening for high-ticket items
    base_demand = 0.72 * historical_sales + 0.28 * max(25.0, 260.0 / np.sqrt(max(cost_price, 5.0)))

    raw_demand = base_demand * price_effect * discount_effect * rating_effect * season_mult * stock_factor
    noise = rng.normal(1.0, 0.055)
    return float(max(4.0, round(raw_demand * noise, 1)))


def generate_synthetic_dataset(
    n_rows: int = 600,
    seed: int = 42,
    include_quality_issues: bool = True,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic e-commerce product & market dataset.

    Note: Synthetic data is generated solely for demonstration when live store data
    is unavailable. Clearly labeled as synthetic in UI and metadata.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    n_templates = len(PRODUCT_TEMPLATES)
    discount_choices = [0.0, 5.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0]
    discount_probs = [0.22, 0.14, 0.18, 0.12, 0.14, 0.10, 0.06, 0.04]

    for i in range(n_rows):
        base_name, category, base_cost, base_markup, base_vel = PRODUCT_TEMPLATES[i % n_templates]
        variant_idx = i // n_templates
        suffix = VARIANT_SUFFIXES[variant_idx % len(VARIANT_SUFFIXES)]
        if variant_idx >= len(VARIANT_SUFFIXES):
            suffix = f"{suffix} V{variant_idx // len(VARIANT_SUFFIXES) + 1}".strip()
        product_name = f"{base_name} {suffix}".strip()
        product_id = f"PRD-{1001 + i}"

        # Realistic variation per SKU/snapshot
        cost_price = round(float(base_cost * rng.uniform(0.84, 1.18)), 2)
        markup = float(base_markup * rng.uniform(0.90, 1.14))
        competitor_price = round(cost_price * markup, 2)

        # Price spread around competitor price so XGBoost learns rich elasticity
        rel_pos = float(rng.uniform(0.76, 1.28))
        # Ensure selling price stays above a reasonable survival floor (>= 1.06 * cost)
        current_price = round(max(cost_price * 1.06, competitor_price * rel_pos), 2)

        customer_ratings = round(float(np.clip(rng.normal(4.32, 0.36), 3.1, 4.95)), 2)
        discount_percentage = float(rng.choice(discount_choices, p=discount_probs))
        seasonal_info = str(rng.choice(config.SEASONS, p=[0.36, 0.15, 0.12, 0.14, 0.11, 0.12]))

        # Intrinsic product velocity -> historical_sales
        intrinsic_pop = float(base_vel * rng.uniform(0.65, 1.45))
        historical_sales = round(max(8.0, intrinsic_pop * (0.85 + 0.08 * (customer_ratings - 3.5))), 1)

        # Available stock varies across tight, balanced, and overstock regimes
        stock_mult = float(rng.choice([0.55, 1.15, 1.85, 2.9], p=[0.18, 0.42, 0.25, 0.15]))
        available_stock = int(max(8, round(historical_sales * stock_mult + rng.integers(-8, 18))))

        prior_price = current_price * float(rng.uniform(0.93, 1.07))
        historical_revenue = round(historical_sales * prior_price, 2)

        product_demand = _simulate_demand(
            category=category,
            cost_price=cost_price,
            current_price=current_price,
            competitor_price=competitor_price,
            historical_sales=historical_sales,
            customer_ratings=customer_ratings,
            discount_percentage=discount_percentage,
            seasonal_info=seasonal_info,
            available_stock=available_stock,
            rng=rng,
        )

        rows.append(
            {
                "product_id": product_id,
                "product_name": product_name,
                "product_category": category,
                "cost_price": cost_price,
                "current_price": current_price,
                "competitor_price": competitor_price,
                "product_demand": product_demand,
                "available_stock": available_stock,
                "historical_sales": historical_sales,
                "customer_ratings": customer_ratings,
                "discount_percentage": discount_percentage,
                "seasonal_info": seasonal_info,
                "historical_revenue": historical_revenue,
            }
        )

    df = pd.DataFrame(rows)

    if include_quality_issues and n_rows >= 40:
        # Inject modest, realistic data quality issues for Module 1 cleaning demonstration
        # 1. Missing values
        df.loc[4, "customer_ratings"] = np.nan
        df.loc[19, "customer_ratings"] = np.nan
        df.loc[33, "competitor_price"] = np.nan
        df.loc[51, "discount_percentage"] = np.nan
        df.loc[74, "seasonal_info"] = np.nan
        df.loc[92, "historical_revenue"] = np.nan
        df.loc[115, "available_stock"] = np.nan
        df.loc[138, "customer_ratings"] = np.nan

        # 2. Invalid records (negative price/stock, out-of-range rating)
        df.loc[25, "current_price"] = -19.99
        df.loc[64, "available_stock"] = -15
        df.loc[87, "customer_ratings"] = 6.7
        df.loc[108, "cost_price"] = 0.0

        # 3. Statistical outliers
        df.loc[142, "product_demand"] = 6400.0
        df.loc[166, "competitor_price"] = 14999.0
        df.loc[191, "historical_sales"] = 4800.0
        df.loc[214, "discount_percentage"] = 95.0

        # 4. Exact duplicate rows appended
        dup_indices = [10, 45, 78, 120, 155, 200]
        dup_indices = [idx for idx in dup_indices if idx < len(df)]
        if dup_indices:
            df = pd.concat([df, df.iloc[dup_indices]], ignore_index=True)

    return df


def save_sample_dataset(
    n_rows: int = 600,
    seed: int = 42,
    include_quality_issues: bool = True,
    path: Path = config.SAMPLE_DATA_PATH,
) -> pd.DataFrame:
    """Generate and persist sample_products.csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset(
        n_rows=n_rows,
        seed=seed,
        include_quality_issues=include_quality_issues,
    )
    df.to_csv(path, index=False)
    return df


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize DataFrame column names using config.COLUMN_ALIASES."""
    renamed = {}
    for col in df.columns:
        clean_key = str(col).strip().lower().replace("_", " ")
        canonical = config.COLUMN_ALIASES.get(clean_key, str(col).strip().lower().replace(" ", "_"))
        renamed[col] = canonical
    out = df.copy()
    out.columns = [renamed[c] for c in out.columns]
    return out


def validate_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Check whether all 13 required e-commerce fields exist in DataFrame."""
    missing = [col for col in config.REQUIRED_COLUMNS if col not in df.columns]
    return (len(missing) == 0, missing)


def load_csv_dataset(source: Path | str | IO[bytes]) -> tuple[pd.DataFrame, list[str]]:
    """Load a CSV from disk or file buffer, normalize column names, and report missing columns."""
    raw = pd.read_csv(source)
    norm = normalize_columns(raw)
    _, missing = validate_schema(norm)
    return norm, missing


def compute_dataset_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics and quality indicators for dataset inspection."""
    numeric_cols = [c for c in config.NUMERIC_COLUMNS if c in df.columns]
    summary = df[numeric_cols].describe().T.round(2) if numeric_cols else pd.DataFrame()
    missing_by_col = df.isna().sum()
    missing_dict = {str(k): int(v) for k, v in missing_by_col.items() if v > 0}
    category_counts = (
        df["product_category"].value_counts(dropna=False).to_dict()
        if "product_category" in df.columns
        else {}
    )
    season_counts = (
        df["seasonal_info"].value_counts(dropna=False).to_dict()
        if "seasonal_info" in df.columns
        else {}
    )
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
        "missing_by_column": missing_dict,
        "numeric_summary": summary,
        "category_counts": category_counts,
        "season_counts": season_counts,
    }
