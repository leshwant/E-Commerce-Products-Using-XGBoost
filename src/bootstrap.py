"""Automatic environment initialization for seamless local and Streamlit Cloud startup."""

import pandas as pd

import config
from src import assets_generator, data_collection, database, prediction, preprocessing, pricing_engine, train_model


def ensure_initialized(catalog_seed_count: int = 48) -> dict[str, str]:
    """
    Guarantee all required runtime files exist on startup:
    1. Brand logo and category product images
    2. SQLite database tables & default settings
    3. Synthetic sample_products.csv and cleaned processed_data.csv
    4. Active product catalog seeded in SQLite
    5. Trained XGBoost model (models/xgboost_model.json + artifacts)
    6. Initial baseline prediction history
    """
    status: dict[str, str] = {}

    # 1. Assets
    assets_generator.ensure_assets()
    status["assets"] = "ready"

    # 2. Database schema & settings
    database.init_db()
    settings = database.get_settings()
    status["database"] = "ready"

    # 3. Sample dataset
    if not config.SAMPLE_DATA_PATH.exists():
        data_collection.save_sample_dataset(
            n_rows=600,
            seed=42,
            include_quality_issues=True,
            path=config.SAMPLE_DATA_PATH,
        )
        status["sample_data"] = "generated"
    else:
        status["sample_data"] = "existing"

    # 4. Processed dataset
    if not config.PROCESSED_DATA_PATH.exists():
        raw_df, _ = data_collection.load_csv_dataset(config.SAMPLE_DATA_PATH)
        cleaned_df, _ = preprocessing.clean_ecommerce_data(raw_df)
        featured_df = preprocessing.engineer_features(cleaned_df)
        config.PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        featured_df.to_csv(config.PROCESSED_DATA_PATH, index=False)
        status["processed_data"] = "generated"
    else:
        cleaned_df = pd.read_csv(config.PROCESSED_DATA_PATH)
        status["processed_data"] = "existing"

    # 5. Seed SQLite catalog if empty
    products_df = database.get_all_products()
    if products_df.empty:
        seed_df = cleaned_df[config.REQUIRED_COLUMNS].head(catalog_seed_count).copy()
        database.upsert_products_df(seed_df, replace_all=True, is_synthetic=1)
        products_df = database.get_all_products()
        status["catalog"] = f"seeded ({len(products_df)} SKUs)"
    else:
        status["catalog"] = f"existing ({len(products_df)} SKUs)"

    # 6. Train XGBoost model if missing
    if not prediction.model_files_ready():
        train_model.train_xgboost_model(
            df=cleaned_df,
            use_monotone_constraints=bool(settings.get("use_monotone_constraints", True)),
            use_tuning=False,
            save_artifacts=True,
        )
        status["model"] = "trained"
    else:
        status["model"] = "existing"

    # 7. Seed initial prediction history if empty
    hist_df = database.get_prediction_history(limit=5)
    if hist_df.empty and not products_df.empty:
        sample_subset = products_df.head(12)
        opt_df = pricing_engine.optimize_portfolio(
            sample_subset,
            strategy=str(settings.get("default_strategy", "Profit Maximization")),
            settings=settings,
        )
        if not opt_df.empty:
            records = []
            for _, row in opt_df.iterrows():
                records.append(
                    {
                        "product_id": row["product_id"],
                        "product_name": row["product_name"],
                        "strategy": row["strategy"],
                        "current_price": row["current_price"],
                        "recommended_price": row["recommended_price"],
                        "price_difference": row["price_difference"],
                        "pct_change": row["pct_change"],
                        "predicted_demand": row["predicted_demand"],
                        "expected_sales": row["expected_sales"],
                        "estimated_revenue": row["estimated_revenue"],
                        "estimated_profit": row["estimated_profit"],
                        "competitor_price": row["competitor_price"],
                        "explanation": row["explanation"],
                        "applied": 0,
                    }
                )
            database.log_predictions_batch(records)
        status["history"] = "seeded"
    else:
        status["history"] = "existing"

    return status
