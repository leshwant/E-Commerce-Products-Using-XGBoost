"""SQLite database management for products, predictions, price audits, model runs, and settings."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import pandas as pd

import config


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection and guarantee deterministic close on exit."""
    config.DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DB_PATH), timeout=20.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables if they do not exist and seed default settings."""
    with get_connection() as conn:
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                product_name TEXT NOT NULL,
                product_category TEXT NOT NULL,
                cost_price REAL NOT NULL,
                current_price REAL NOT NULL,
                competitor_price REAL NOT NULL,
                product_demand REAL NOT NULL,
                available_stock INTEGER NOT NULL,
                historical_sales REAL NOT NULL,
                customer_ratings REAL NOT NULL,
                discount_percentage REAL NOT NULL,
                seasonal_info TEXT NOT NULL,
                historical_revenue REAL NOT NULL,
                min_price_limit REAL,
                max_price_limit REAL,
                image_path TEXT,
                is_synthetic INTEGER DEFAULT 1,
                updated_at TEXT NOT NULL
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id TEXT NOT NULL,
                product_name TEXT,
                strategy TEXT NOT NULL,
                current_price REAL NOT NULL,
                recommended_price REAL NOT NULL,
                price_difference REAL NOT NULL,
                pct_change REAL NOT NULL,
                predicted_demand REAL NOT NULL,
                expected_sales REAL NOT NULL,
                estimated_revenue REAL NOT NULL,
                estimated_profit REAL NOT NULL,
                competitor_price REAL NOT NULL,
                explanation TEXT,
                applied INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS price_change_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id TEXT NOT NULL,
                old_price REAL,
                new_price REAL,
                old_competitor_price REAL,
                new_competitor_price REAL,
                old_stock INTEGER,
                new_stock INTEGER,
                new_sales_units REAL,
                trigger_source TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                dataset_rows INTEGER NOT NULL,
                train_rows INTEGER NOT NULL,
                test_rows INTEGER NOT NULL,
                mae REAL NOT NULL,
                mse REAL NOT NULL,
                rmse REAL NOT NULL,
                r2 REAL NOT NULL,
                cv_r2_mean REAL,
                params_json TEXT,
                is_tuned INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        now = _utc_now()
        for key, val in config.DEFAULT_SETTINGS.items():
            cur.execute(
                "INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(val), now),
            )
        conn.commit()


def get_settings() -> dict[str, Any]:
    """Load application settings from SQLite with defaults fallback."""
    init_db()
    result = dict(config.DEFAULT_SETTINGS)
    with get_connection() as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
        for row in rows:
            try:
                result[row["key"]] = json.loads(row["value"])
            except json.JSONDecodeError:
                result[row["key"]] = row["value"]
    return result


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """Persist setting key-value updates to SQLite."""
    init_db()
    now = _utc_now()
    with get_connection() as conn:
        for key, val in updates.items():
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, json.dumps(val), now),
            )
        conn.commit()
    return get_settings()


def reset_settings() -> dict[str, Any]:
    """Restore all settings to factory defaults."""
    return save_settings(config.DEFAULT_SETTINGS)


def get_all_products() -> pd.DataFrame:
    """Return all catalog products from SQLite as a DataFrame."""
    init_db()
    with get_connection() as conn:
        df = pd.read_sql_query("SELECT * FROM products ORDER BY product_id ASC", conn)
    return df


def get_product_by_id(product_id: str) -> dict[str, Any] | None:
    """Return a single product record by ID."""
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM products WHERE product_id = ?", (product_id,)
        ).fetchone()
    return dict(row) if row else None


def upsert_product(product: dict[str, Any]) -> None:
    """Insert or update a single product in SQLite."""
    init_db()
    now = _utc_now()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO products (
                product_id, product_name, product_category, cost_price, current_price,
                competitor_price, product_demand, available_stock, historical_sales,
                customer_ratings, discount_percentage, seasonal_info, historical_revenue,
                min_price_limit, max_price_limit, image_path, is_synthetic, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(product_id) DO UPDATE SET
                product_name = excluded.product_name,
                product_category = excluded.product_category,
                cost_price = excluded.cost_price,
                current_price = excluded.current_price,
                competitor_price = excluded.competitor_price,
                product_demand = excluded.product_demand,
                available_stock = excluded.available_stock,
                historical_sales = excluded.historical_sales,
                customer_ratings = excluded.customer_ratings,
                discount_percentage = excluded.discount_percentage,
                seasonal_info = excluded.seasonal_info,
                historical_revenue = excluded.historical_revenue,
                min_price_limit = excluded.min_price_limit,
                max_price_limit = excluded.max_price_limit,
                image_path = excluded.image_path,
                is_synthetic = excluded.is_synthetic,
                updated_at = excluded.updated_at
            """,
            (
                str(product["product_id"]),
                str(product["product_name"]),
                str(product["product_category"]),
                float(product["cost_price"]),
                float(product["current_price"]),
                float(product["competitor_price"]),
                float(product["product_demand"]),
                int(round(float(product["available_stock"]))),
                float(product["historical_sales"]),
                float(product["customer_ratings"]),
                float(product["discount_percentage"]),
                str(product["seasonal_info"]),
                float(product["historical_revenue"]),
                float(product["min_price_limit"]) if product.get("min_price_limit") is not None else None,
                float(product["max_price_limit"]) if product.get("max_price_limit") is not None else None,
                product.get("image_path"),
                int(product.get("is_synthetic", 1)),
                now,
            ),
        )
        conn.commit()


def upsert_products_df(df: pd.DataFrame, replace_all: bool = False, is_synthetic: int = 1) -> int:
    """Bulk insert or update products from a cleaned DataFrame."""
    init_db()
    now = _utc_now()
    records = []
    for _, row in df.iterrows():
        records.append(
            (
                str(row["product_id"]),
                str(row["product_name"]),
                str(row["product_category"]),
                float(row["cost_price"]),
                float(row["current_price"]),
                float(row["competitor_price"]),
                float(row["product_demand"]),
                int(round(float(row["available_stock"]))),
                float(row["historical_sales"]),
                float(row["customer_ratings"]),
                float(row["discount_percentage"]),
                str(row["seasonal_info"]),
                float(row["historical_revenue"]),
                float(row["min_price_limit"]) if "min_price_limit" in df.columns and pd.notna(row.get("min_price_limit")) else None,
                float(row["max_price_limit"]) if "max_price_limit" in df.columns and pd.notna(row.get("max_price_limit")) else None,
                str(row["image_path"]) if "image_path" in df.columns and pd.notna(row.get("image_path")) else None,
                int(row.get("is_synthetic", is_synthetic)) if "is_synthetic" in df.columns else int(is_synthetic),
                now,
            )
        )

    with get_connection() as conn:
        if replace_all:
            conn.execute("DELETE FROM products")
        conn.executemany(
            """
            INSERT INTO products (
                product_id, product_name, product_category, cost_price, current_price,
                competitor_price, product_demand, available_stock, historical_sales,
                customer_ratings, discount_percentage, seasonal_info, historical_revenue,
                min_price_limit, max_price_limit, image_path, is_synthetic, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(product_id) DO UPDATE SET
                product_name = excluded.product_name,
                product_category = excluded.product_category,
                cost_price = excluded.cost_price,
                current_price = excluded.current_price,
                competitor_price = excluded.competitor_price,
                product_demand = excluded.product_demand,
                available_stock = excluded.available_stock,
                historical_sales = excluded.historical_sales,
                customer_ratings = excluded.customer_ratings,
                discount_percentage = excluded.discount_percentage,
                seasonal_info = excluded.seasonal_info,
                historical_revenue = excluded.historical_revenue,
                min_price_limit = COALESCE(excluded.min_price_limit, products.min_price_limit),
                max_price_limit = COALESCE(excluded.max_price_limit, products.max_price_limit),
                image_path = COALESCE(excluded.image_path, products.image_path),
                is_synthetic = excluded.is_synthetic,
                updated_at = excluded.updated_at
            """,
            records,
        )
        conn.commit()
    return len(records)


def delete_product(product_id: str) -> bool:
    """Delete a product from SQLite by ID."""
    init_db()
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM products WHERE product_id = ?", (product_id,))
        conn.commit()
        return cur.rowcount > 0


def log_prediction(record: dict[str, Any]) -> int:
    """Insert a pricing prediction/recommendation record into SQLite."""
    init_db()
    now = _utc_now()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_history (
                product_id, product_name, strategy, current_price, recommended_price,
                price_difference, pct_change, predicted_demand, expected_sales,
                estimated_revenue, estimated_profit, competitor_price, explanation,
                applied, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(record["product_id"]),
                str(record.get("product_name", "")),
                str(record["strategy"]),
                float(record["current_price"]),
                float(record["recommended_price"]),
                float(record["price_difference"]),
                float(record["pct_change"]),
                float(record["predicted_demand"]),
                float(record["expected_sales"]),
                float(record["estimated_revenue"]),
                float(record["estimated_profit"]),
                float(record["competitor_price"]),
                str(record.get("explanation", "")),
                int(record.get("applied", 0)),
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def log_predictions_batch(records: list[dict[str, Any]]) -> int:
    """Bulk insert prediction records."""
    init_db()
    now = _utc_now()
    rows = [
        (
            str(r["product_id"]),
            str(r.get("product_name", "")),
            str(r["strategy"]),
            float(r["current_price"]),
            float(r["recommended_price"]),
            float(r["price_difference"]),
            float(r["pct_change"]),
            float(r["predicted_demand"]),
            float(r["expected_sales"]),
            float(r["estimated_revenue"]),
            float(r["estimated_profit"]),
            float(r["competitor_price"]),
            str(r.get("explanation", "")),
            int(r.get("applied", 0)),
            now,
        )
        for r in records
    ]
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO prediction_history (
                product_id, product_name, strategy, current_price, recommended_price,
                price_difference, pct_change, predicted_demand, expected_sales,
                estimated_revenue, estimated_profit, competitor_price, explanation,
                applied, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def get_prediction_history(
    limit: int = 500,
    product_id: str | None = None,
    strategy: str | None = None,
) -> pd.DataFrame:
    """Query prediction history ordered by latest first."""
    init_db()
    query = "SELECT * FROM prediction_history WHERE 1=1"
    params: list[Any] = []
    if product_id:
        query += " AND product_id = ?"
        params.append(product_id)
    if strategy:
        query += " AND strategy = ?"
        params.append(strategy)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)


def clear_prediction_history() -> None:
    """Clear prediction_history and price_change_history tables."""
    init_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM prediction_history")
        conn.execute("DELETE FROM price_change_history")
        conn.commit()


def log_price_change(record: dict[str, Any]) -> int:
    """Record a price or market-state update event in price_change_history."""
    init_db()
    now = _utc_now()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO price_change_history (
                product_id, old_price, new_price, old_competitor_price, new_competitor_price,
                old_stock, new_stock, new_sales_units, trigger_source, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(record["product_id"]),
                record.get("old_price"),
                record.get("new_price"),
                record.get("old_competitor_price"),
                record.get("new_competitor_price"),
                record.get("old_stock"),
                record.get("new_stock"),
                record.get("new_sales_units"),
                str(record.get("trigger_source", "Manual Update")),
                str(record.get("notes", "")),
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_price_change_history(limit: int = 500, product_id: str | None = None) -> pd.DataFrame:
    """Fetch price and market-update audit log."""
    init_db()
    query = "SELECT * FROM price_change_history WHERE 1=1"
    params: list[Any] = []
    if product_id:
        query += " AND product_id = ?"
        params.append(product_id)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)


def log_model_run(record: dict[str, Any]) -> int:
    """Log an XGBoost training run with evaluation metrics."""
    init_db()
    now = _utc_now()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO model_runs (
                model_name, dataset_rows, train_rows, test_rows,
                mae, mse, rmse, r2, cv_r2_mean, params_json, is_tuned, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(record.get("model_name", "XGBRegressor")),
                int(record["dataset_rows"]),
                int(record["train_rows"]),
                int(record["test_rows"]),
                float(record["mae"]),
                float(record["mse"]),
                float(record["rmse"]),
                float(record["r2"]),
                float(record["cv_r2_mean"]) if record.get("cv_r2_mean") is not None else None,
                json.dumps(record.get("params", {})),
                int(record.get("is_tuned", 0)),
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_model_runs(limit: int = 50) -> pd.DataFrame:
    """Retrieve model training history."""
    init_db()
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_runs ORDER BY id DESC LIMIT ?",
            conn,
            params=[int(limit)],
        )
