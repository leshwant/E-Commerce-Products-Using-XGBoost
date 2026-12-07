"""Module 3.5: Continuous market feedback loop connecting Module 3 back to Module 1 & Module 2."""

from datetime import datetime, timezone
from typing import Any

import pandas as pd

import config
from src import data_collection, database, preprocessing, pricing_engine, train_model


def append_feedback_observation_to_dataset(product: dict[str, Any]) -> int:
    """
    Append a newly observed market snapshot into processed_data.csv so future
    XGBoost retraining cycles incorporate live market feedback.
    """
    if config.PROCESSED_DATA_PATH.exists():
        hist_df = pd.read_csv(config.PROCESSED_DATA_PATH)
    elif config.SAMPLE_DATA_PATH.exists():
        raw_df, _ = data_collection.load_csv_dataset(config.SAMPLE_DATA_PATH)
        cleaned_df, _ = preprocessing.clean_ecommerce_data(raw_df)
        hist_df = preprocessing.engineer_features(cleaned_df)
    else:
        raw_df = data_collection.generate_synthetic_dataset(n_rows=600, seed=42)
        cleaned_df, _ = preprocessing.clean_ecommerce_data(raw_df)
        hist_df = preprocessing.engineer_features(cleaned_df)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    fb_row = {col: product.get(col) for col in config.REQUIRED_COLUMNS}
    fb_row["product_id"] = f"{product['product_id']}-FB-{stamp}"
    fb_df = preprocessing.engineer_features(pd.DataFrame([fb_row]))

    combined = pd.concat([hist_df, fb_df], ignore_index=True)
    config.PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(config.PROCESSED_DATA_PATH, index=False)
    return int(len(combined))


def apply_recommended_price(
    product_id: str,
    recommendation: dict[str, Any],
    trigger_source: str = "Price Optimization Apply",
    notes: str = "",
) -> dict[str, Any]:
    """
    Apply an AI-recommended selling price to a catalog product in SQLite and record
    both the audit log and prediction history entry.
    """
    product = database.get_product_by_id(product_id)
    if product is None:
        raise ValueError(f"Product '{product_id}' not found in database.")

    old_price = float(product["current_price"])
    new_price = float(recommendation["recommended_price"])

    updated = dict(product)
    updated["current_price"] = new_price
    updated["product_demand"] = float(recommendation["predicted_demand"])
    database.upsert_product(updated)

    database.log_price_change(
        {
            "product_id": product_id,
            "old_price": old_price,
            "new_price": new_price,
            "old_competitor_price": float(product["competitor_price"]),
            "new_competitor_price": float(product["competitor_price"]),
            "old_stock": int(product["available_stock"]),
            "new_stock": int(product["available_stock"]),
            "new_sales_units": None,
            "trigger_source": trigger_source,
            "notes": notes or f"Applied {recommendation['strategy']} recommendation.",
        }
    )

    database.log_prediction(
        {
            "product_id": product_id,
            "product_name": updated["product_name"],
            "strategy": recommendation["strategy"],
            "current_price": old_price,
            "recommended_price": new_price,
            "price_difference": round(new_price - old_price, 2),
            "pct_change": recommendation["pct_change"],
            "predicted_demand": recommendation["predicted_demand"],
            "expected_sales": recommendation["expected_sales"],
            "estimated_revenue": recommendation["estimated_revenue"],
            "estimated_profit": recommendation["estimated_profit"],
            "competitor_price": recommendation["competitor_price"],
            "explanation": recommendation["explanation"],
            "applied": 1,
        }
    )

    return updated


def process_market_feedback(
    product_id: str,
    new_competitor_price: float | None = None,
    new_sales_units: float | None = None,
    new_available_stock: int | None = None,
    new_discount_percentage: float | None = None,
    new_seasonal_info: str | None = None,
    strategy: str = "Profit Maximization",
    append_to_training_data: bool = True,
    notes: str = "",
) -> dict[str, Any]:
    """
    Process a market feedback event for a product:
    1. Update product market state in SQLite
    2. Record audit log in price_change_history
    3. Append market snapshot to processed_data.csv (Module 1 feedback link)
    4. Recalculate dynamic price recommendation via Module 2/3
    5. Log updated prediction in prediction_history
    """
    before = database.get_product_by_id(product_id)
    if before is None:
        raise ValueError(f"Product '{product_id}' not found in database.")

    after = dict(before)
    old_comp = float(before["competitor_price"])
    old_stock = int(before["available_stock"])

    if new_competitor_price is not None and new_competitor_price > 0:
        after["competitor_price"] = round(float(new_competitor_price), 2)

    if new_available_stock is not None and new_available_stock >= 0:
        after["available_stock"] = int(new_available_stock)

    if new_sales_units is not None and new_sales_units >= 0:
        obs_sales = float(new_sales_units)
        # Update observed demand and rolling historical metrics
        after["product_demand"] = round(obs_sales, 1)
        after["historical_sales"] = round(
            0.6 * float(before["historical_sales"]) + 0.4 * obs_sales, 1
        )
        after["historical_revenue"] = round(
            float(before["historical_revenue"]) + obs_sales * float(before["current_price"]), 2
        )

    if new_discount_percentage is not None:
        after["discount_percentage"] = round(float(max(0.0, min(80.0, new_discount_percentage))), 1)

    if new_seasonal_info:
        after["seasonal_info"] = str(new_seasonal_info)

    database.upsert_product(after)

    database.log_price_change(
        {
            "product_id": product_id,
            "old_price": float(before["current_price"]),
            "new_price": float(after["current_price"]),
            "old_competitor_price": old_comp,
            "new_competitor_price": float(after["competitor_price"]),
            "old_stock": old_stock,
            "new_stock": int(after["available_stock"]),
            "new_sales_units": float(new_sales_units) if new_sales_units is not None else None,
            "trigger_source": "Market Feedback Update",
            "notes": notes or "User-submitted market state update & instant recalculation.",
        }
    )

    dataset_rows = None
    if append_to_training_data:
        dataset_rows = append_feedback_observation_to_dataset(after)

    recalc = pricing_engine.optimize_product_price(after, strategy=strategy)

    database.log_prediction(
        {
            "product_id": product_id,
            "product_name": after["product_name"],
            "strategy": strategy,
            "current_price": recalc["current_price"],
            "recommended_price": recalc["recommended_price"],
            "price_difference": recalc["price_difference"],
            "pct_change": recalc["pct_change"],
            "predicted_demand": recalc["predicted_demand"],
            "expected_sales": recalc["expected_sales"],
            "estimated_revenue": recalc["estimated_revenue"],
            "estimated_profit": recalc["estimated_profit"],
            "competitor_price": recalc["competitor_price"],
            "explanation": recalc["explanation"],
            "applied": 0,
        }
    )

    return {
        "before": before,
        "after": after,
        "recommendation": recalc,
        "dataset_rows": dataset_rows,
    }


def retrain_model_with_feedback(
    use_tuning: bool = False,
    use_monotone_constraints: bool = True,
) -> dict[str, Any]:
    """Retrain the XGBoost model using the latest processed_data.csv (including feedback rows)."""
    if config.PROCESSED_DATA_PATH.exists():
        df = pd.read_csv(config.PROCESSED_DATA_PATH)
    else:
        raw_df, _ = data_collection.load_csv_dataset(config.SAMPLE_DATA_PATH)
        df, _ = preprocessing.clean_ecommerce_data(raw_df)

    return train_model.train_xgboost_model(
        df=df,
        use_tuning=use_tuning,
        use_monotone_constraints=use_monotone_constraints,
        save_artifacts=True,
    )
