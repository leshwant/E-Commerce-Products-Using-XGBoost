"""Comprehensive end-to-end tests for Modules 1, 2, 3, SQLite, feedback loop, and Streamlit pages."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import io
import pandas as pd
import pytest

import config
from src import (
    assets_generator,
    bootstrap,
    data_collection,
    database,
    feedback,
    market_analytics,
    prediction,
    preprocessing,
    pricing_engine,
    train_model,
)


@pytest.fixture(scope="session", autouse=True)
def initialized_workspace():
    """Ensure assets, datasets, database, and baseline XGBoost model are initialized once."""
    status = bootstrap.ensure_initialized()
    assert status["assets"] == "ready"
    assert status["database"] == "ready"
    assert config.SAMPLE_DATA_PATH.exists()
    assert config.PROCESSED_DATA_PATH.exists()
    assert config.MODEL_PATH.exists()
    assert config.DB_PATH.exists()
    assert config.LOGO_PATH.exists()
    return status


def test_module1_data_collection_and_cleaning():
    raw_df = data_collection.generate_synthetic_dataset(n_rows=300, seed=7, include_quality_issues=True)
    assert len(raw_df) > 300  # includes injected duplicates
    ok, missing = data_collection.validate_schema(raw_df)
    assert ok and missing == []

    # Test CSV upload normalization with human-readable column names
    aliased = raw_df.rename(
        columns={
            "product_id": "Product ID",
            "product_name": "Product Name",
            "current_price": "Current Selling Price",
            "cost_price": "Product Cost Price",
        }
    )
    buf = io.StringIO(aliased.to_csv(index=False))
    loaded, missing_up = data_collection.load_csv_dataset(buf)
    assert missing_up == []
    assert "product_id" in loaded.columns

    # Cleaning
    cleaned, report = preprocessing.clean_ecommerce_data(raw_df, outlier_method="IQR (Winsorize)")
    assert report["missing_cells_initial"] > 0
    assert report["duplicates_removed"] > 0
    assert report["invalid_records_detected"] > 0
    assert report["outliers_detected"] > 0
    assert report["remaining_missing_cells"] == 0
    assert (cleaned["current_price"] > 0).all()
    assert (cleaned["cost_price"] > 0).all()
    assert (cleaned["available_stock"] >= 0).all()
    assert ((cleaned["customer_ratings"] >= 1.0) & (cleaned["customer_ratings"] <= 5.0)).all()

    # Preprocessing & feature engineering
    prep = preprocessing.prepare_training_data(cleaned, test_size=0.2, save_processed=False)
    assert len(prep["X_train"]) + len(prep["X_test"]) == len(cleaned)
    assert "price_to_competitor_ratio" in prep["featured_df"].columns
    assert "gross_margin_pct" in prep["featured_df"].columns


def test_module2_training_tuning_evaluation_and_shap():
    df = pd.read_csv(config.PROCESSED_DATA_PATH)
    res = train_model.train_xgboost_model(
        df=df,
        use_tuning=True,
        n_iter=4,
        cv_folds=3,
        use_monotone_constraints=True,
        save_artifacts=False,
    )
    metrics = res["metrics"]
    assert set(["mae", "mse", "rmse", "r2"]).issubset(metrics.keys())
    assert metrics["r2"] > 0.70
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= metrics["mae"] * 0.8
    assert not res["feature_importance"].empty
    assert res["shap_summary"] is not None
    assert len(res["tuning_results"]) > 0

    # Active saved pipeline predictions & local explanation
    model, artifacts = prediction.load_trained_pipeline()
    sample_row = database.get_all_products().iloc[0].to_dict()
    pred = prediction.predict_single_product(sample_row, model=model, artifacts=artifacts)
    assert pred["predicted_demand"] >= 0
    assert pred["expected_sales"] <= sample_row["available_stock"]

    local_exp = prediction.explain_single_prediction(sample_row, model=model, artifacts=artifacts)
    assert not local_exp["contributions"].empty


def test_module3_pricing_strategies_and_constraints():
    products_df = database.get_all_products()
    assert not products_df.empty
    settings = database.get_settings()
    min_margin_frac = float(settings["min_profit_margin_pct"]) / 100.0
    g_min = float(settings["global_min_price"])
    g_max = float(settings["global_max_price"])

    model, artifacts = prediction.load_trained_pipeline()
    sample_prod = products_df.iloc[0].to_dict()

    comparison = pricing_engine.compare_all_strategies(
        sample_prod, settings=settings, model=model, artifacts=artifacts
    )
    assert set(comparison.keys()) == set(config.PRICING_STRATEGIES)

    for strat, rec in comparison.items():
        rec_price = rec["recommended_price"]
        margin = (rec_price - float(sample_prod["cost_price"])) / rec_price
        assert margin >= min_margin_frac - 1e-3, f"{strat} violated min margin!"
        assert g_min <= rec_price <= g_max, f"{strat} violated global limits!"
        assert len(rec["explanation"]) > 20
        assert not rec["curve_df"].empty

    # Portfolio KPIs
    opt_df = pricing_engine.optimize_portfolio(
        products_df.head(15), strategy="Profit Maximization", settings=settings, model=model, artifacts=artifacts
    )
    kpis = market_analytics.compute_portfolio_kpis(opt_df)
    assert kpis["total_products"] == 15
    assert kpis["recommended_total_profit"] >= kpis["current_total_profit"] - 1e-2


def test_database_crud_and_market_feedback_loop():
    test_id = "PRD-TEST-999"
    database.delete_product(test_id)
    database.upsert_product(
        {
            "product_id": test_id,
            "product_name": "Unit Test Wireless Mouse",
            "product_category": "Electronics",
            "cost_price": 20.0,
            "current_price": 45.0,
            "competitor_price": 42.0,
            "product_demand": 80.0,
            "available_stock": 120,
            "historical_sales": 75.0,
            "customer_ratings": 4.5,
            "discount_percentage": 10.0,
            "seasonal_info": "Regular",
            "historical_revenue": 3375.0,
            "is_synthetic": 0,
        }
    )

    fetched = database.get_product_by_id(test_id)
    assert fetched is not None
    assert fetched["product_name"] == "Unit Test Wireless Mouse"

    # Market feedback event
    fb_out = feedback.process_market_feedback(
        product_id=test_id,
        new_competitor_price=38.0,
        new_sales_units=95.0,
        new_available_stock=105,
        strategy="Competitive Pricing",
        append_to_training_data=False,
        notes="Pytest market feedback check",
    )
    assert fb_out["after"]["competitor_price"] == 38.0
    assert fb_out["after"]["available_stock"] == 105
    assert fb_out["recommendation"]["recommended_price"] > 20.0

    # Apply recommended price
    updated = feedback.apply_recommended_price(
        product_id=test_id,
        recommendation=fb_out["recommendation"],
        trigger_source="Pytest Apply",
    )
    assert updated["current_price"] == fb_out["recommendation"]["recommended_price"]

    # Clean up test SKU from products & history logs so demo DB stays pristine
    assert database.delete_product(test_id) is True
    with database.get_connection() as conn:
        conn.execute("DELETE FROM prediction_history WHERE product_id = ?", (test_id,))
        conn.execute("DELETE FROM price_change_history WHERE product_id = ?", (test_id,))


def test_streamlit_all_pages_render_without_exceptions():
    from streamlit.testing.v1 import AppTest

    # Test main app.py router
    app_at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=45)
    app_at.run()
    assert not app_at.exception, f"app.py raised exception: {app_at.exception}"

    # Test all 11 individual pages and category image assets
    for cat in config.CATEGORIES:
        img_path = Path(assets_generator.get_product_image_path(cat))
        assert img_path.exists(), f"Missing product image for {cat}"

    page_files = sorted((ROOT_DIR / "pages").glob("*.py"))
    assert len(page_files) == 11

    for page_path in page_files:
        at = AppTest.from_file(str(page_path), default_timeout=45)
        at.run()
        assert not at.exception, f"Page {page_path.name} raised exception: {at.exception}"
