"""Module 3.1, 3.2, 3.3: Dynamic price optimization engine with constraints and strategy explanations."""

from typing import Any

import numpy as np
import pandas as pd

import config
from src import database, prediction


def compute_price_bounds(product: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """
    Calculate the enforceable price corridor [low_bound, high_bound] respecting:
    1. Configured minimum profit margin
    2. Global administrator price limits
    3. Per-product min/max price limits (if configured)
    4. Maximum single-step price change guardrail
    """
    cost = float(product["cost_price"])
    current_price = float(product["current_price"])

    min_margin_pct = float(settings.get("min_profit_margin_pct", 15.0))
    min_margin_frac = min(max(min_margin_pct / 100.0, 0.0), 0.90)
    margin_floor = cost / max(1.0 - min_margin_frac, 0.05)

    global_min = float(settings.get("global_min_price", 5.0))
    global_max = float(settings.get("global_max_price", 5000.0))

    prod_min = product.get("min_price_limit")
    prod_max = product.get("max_price_limit")

    hard_min = max(
        margin_floor,
        global_min,
        float(prod_min) if prod_min is not None and pd.notna(prod_min) else 0.0,
    )
    hard_max = min(
        global_max,
        float(prod_max) if prod_max is not None and pd.notna(prod_max) else global_max,
    )

    max_change_pct = float(settings.get("max_price_change_pct", 35.0))
    change_frac = min(max(max_change_pct / 100.0, 0.05), 0.95)
    step_low = current_price * (1.0 - change_frac)
    step_high = current_price * (1.0 + change_frac)

    constraint_conflict = False
    if hard_min > hard_max:
        # Profit margin floor exceeds max price limit: enforce margin floor safely and flag warning
        hard_max = round(hard_min * 1.10, 2)
        constraint_conflict = True

    low_bound = max(hard_min, step_low) if step_low <= hard_max else hard_min
    high_bound = min(hard_max, step_high) if step_high >= hard_min else hard_max

    if low_bound > high_bound:
        low_bound = hard_min
        high_bound = hard_max

    return {
        "margin_floor": round(margin_floor, 2),
        "hard_min": round(hard_min, 2),
        "hard_max": round(hard_max, 2),
        "low_bound": round(low_bound, 2),
        "high_bound": round(high_bound, 2),
        "min_margin_pct": round(min_margin_pct, 2),
        "constraint_conflict": constraint_conflict,
    }


def _build_candidate_grid(
    low_bound: float,
    high_bound: float,
    current_price: float,
    competitor_price: float,
    steps: int = 80,
) -> np.ndarray:
    """Create a sorted array of unique candidate prices inside [low_bound, high_bound]."""
    if np.isclose(low_bound, high_bound):
        return np.array([round(low_bound, 2)], dtype=float)
    grid = np.linspace(low_bound, high_bound, max(int(steps), 25))
    anchors = [low_bound, high_bound]
    for p in (current_price, competitor_price):
        if low_bound <= p <= high_bound:
            anchors.append(p)
    combined = np.unique(np.round(np.concatenate([grid, anchors]), 2))
    return np.sort(combined)


def _select_from_strategy(
    strategy: str,
    curve_df: pd.DataFrame,
    product: dict[str, Any],
    baseline: dict[str, Any],
    bounds: dict[str, Any],
    settings: dict[str, Any],
) -> tuple[pd.Series, str]:
    """Select the best candidate price row according to the requested pricing strategy."""
    curr_price = float(product["current_price"])
    comp_price = float(product["competitor_price"])
    stock = float(product["available_stock"])
    hist_sales = float(product["historical_sales"])
    rating = float(product["customer_ratings"])
    season = str(product["seasonal_info"])

    base_demand = float(baseline["predicted_demand"])
    demand_momentum = base_demand / max(hist_sales, 1.0)
    stock_coverage = stock / max(base_demand, 1.0)
    season_mult = config.SEASON_MULTIPLIER_MAP.get(season, 1.0)

    if strategy == "Competitive Pricing":
        undercut_pct = float(settings.get("competitive_undercut_pct", 2.5))
        if rating >= 4.55 and stock_coverage < 1.25:
            target = comp_price * 1.015
            stance = "quality-backed slight premium (+1.5% vs competitor)"
        elif curr_price > comp_price:
            target = comp_price * (1.0 - undercut_pct / 100.0)
            stance = f"undercutting competitor by {undercut_pct:.1f}% to capture share"
        else:
            target = comp_price * (1.0 - max(undercut_pct * 0.5, 0.5) / 100.0)
            stance = "maintaining sharp competitive parity below competitor price"

        clamped_target = float(np.clip(target, bounds["low_bound"], bounds["high_bound"]))
        # Evaluate a tight +-4% corridor around competitive target to maximize profit near target
        band = max(clamped_target * 0.04, 1.0)
        corridor = curve_df[
            (curve_df["price"] >= clamped_target - band)
            & (curve_df["price"] <= clamped_target + band)
        ]
        if corridor.empty:
            corridor = curve_df.iloc[
                [(curve_df["price"] - clamped_target).abs().idxmin()]
            ]

        # Rank corridor candidates by closeness to competitive target + profit health
        dist_penalty = (corridor["price"] - clamped_target).abs() / max(clamped_target, 1.0)
        prof_norm = corridor["estimated_profit"] / max(float(curve_df["estimated_profit"].max()), 1.0)
        score = prof_norm * 0.45 - dist_penalty * 0.55
        best_idx = score.idxmax()
        chosen = curve_df.loc[best_idx]

        comp_gap_after = ((chosen["price"] - comp_price) / max(comp_price, 0.01)) * 100.0
        explanation = (
            f"Competitive Pricing selected ${chosen['price']:,.2f} ({comp_gap_after:+.1f}% vs "
            f"competitor ${comp_price:,.2f}), {stance}. At this price, XGBoost forecasts "
            f"{chosen['predicted_demand']:.1f} units demand ({chosen['expected_sales']:.1f} expected sales "
            f"capped by {int(stock)} stock) yielding {chosen['margin_pct']:.1f}% margin "
            f"(above {bounds['min_margin_pct']:.1f}% floor)."
        )
        return chosen, explanation

    if strategy == "Demand-Based Pricing":
        surge_thresh = float(settings.get("demand_surge_threshold", 1.20))
        soft_thresh = float(settings.get("demand_soft_threshold", 0.85))

        max_prof = max(float(curve_df["estimated_profit"].max()), 1.0)
        max_rev = max(float(curve_df["estimated_revenue"].max()), 1.0)
        prof_norm = curve_df["estimated_profit"] / max_prof
        rev_norm = curve_df["estimated_revenue"] / max_rev

        if demand_momentum >= surge_thresh or stock_coverage < 0.85 or season_mult >= 1.25:
            # High demand / scarce stock -> bias toward yield & stock protection
            # Penalize candidates that vastly exceed available stock
            stockout_ratio = np.maximum(curve_df["predicted_demand"] - stock, 0.0) / max(stock, 1.0)
            score = prof_norm * 0.78 + rev_norm * 0.22 - 0.18 * stockout_ratio
            regime = "High-Demand / Yield-Protection"
            action_note = (
                f"strong demand signal (momentum {demand_momentum:.2f}x, {stock_coverage:.2f}x stock coverage, "
                f"{season} multiplier {season_mult:.2f}x) supports margin expansion without wasting scarce inventory"
            )
        elif demand_momentum <= soft_thresh or stock_coverage > 2.2:
            # Soft demand / excess stock -> bias toward volume & revenue turnover
            turnover_norm = curve_df["expected_sales"] / max(float(curve_df["expected_sales"].max()), 1.0)
            score = turnover_norm * 0.40 + rev_norm * 0.35 + prof_norm * 0.25
            regime = "Demand-Stimulation / Inventory Turnover"
            action_note = (
                f"softer demand / ample stock ({stock_coverage:.2f}x coverage, {int(stock)} units on hand) "
                f"favors demand-stimulating pricing to accelerate unit velocity and cash recovery"
            )
        else:
            # Balanced demand -> joint profit & revenue optimum
            score = prof_norm * 0.65 + rev_norm * 0.35
            regime = "Balanced Demand Elasticity"
            action_note = (
                f"steady demand ({demand_momentum:.2f}x historical pace, {stock_coverage:.2f}x stock coverage) "
                f"balances unit velocity and profit margin"
            )

        best_idx = score.idxmax()
        chosen = curve_df.loc[best_idx]
        explanation = (
            f"Demand-Based Pricing ({regime}) recommends ${chosen['price']:,.2f}: {action_note}. "
            f"XGBoost projects {chosen['predicted_demand']:.1f} units demand ({chosen['expected_sales']:.1f} "
            f"expected sales) and ${chosen['estimated_profit']:,.2f} profit while staying within "
            f"[${bounds['low_bound']:,.2f}, ${bounds['high_bound']:,.2f}]."
        )
        return chosen, explanation

    # Default: Profit Maximization
    # Maximize profit; tie-break on revenue, then proximity to current_price
    best_profit = float(curve_df["estimated_profit"].max())
    near_best = curve_df[curve_df["estimated_profit"] >= best_profit - 1e-4].copy()
    near_best["dist"] = (near_best["price"] - curr_price).abs()
    chosen = near_best.sort_values(
        by=["estimated_profit", "estimated_revenue", "dist"],
        ascending=[False, False, True],
    ).iloc[0]

    profit_lift = float(chosen["estimated_profit"]) - float(baseline["estimated_profit"])
    explanation = (
        f"Profit Maximization scanned {len(curve_df)} valid prices within "
        f"[${bounds['low_bound']:,.2f}, ${bounds['high_bound']:,.2f}] and selected ${chosen['price']:,.2f}, "
        f"maximizing expected profit at ${chosen['estimated_profit']:,.2f} "
        f"({profit_lift:+,.2f} vs current) with {chosen['predicted_demand']:.1f} predicted demand units, "
        f"{chosen['expected_sales']:.1f} stock-constrained sales, and {chosen['margin_pct']:.1f}% margin."
    )
    return chosen, explanation


def optimize_product_price(
    product: dict[str, Any],
    strategy: str = "Profit Maximization",
    settings: dict[str, Any] | None = None,
    model=None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run full dynamic price optimization for a single product under the given strategy
    and administrator constraints.
    """
    if settings is None:
        settings = database.get_settings()
    if model is None or artifacts is None:
        model, artifacts = prediction.load_trained_pipeline()

    bounds = compute_price_bounds(product, settings)
    curr_price = float(product["current_price"])
    comp_price = float(product["competitor_price"])
    cost_price = float(product["cost_price"])

    baseline = prediction.predict_single_product(product, model=model, artifacts=artifacts)
    grid_prices = _build_candidate_grid(
        low_bound=bounds["low_bound"],
        high_bound=bounds["high_bound"],
        current_price=curr_price,
        competitor_price=comp_price,
        steps=int(settings.get("price_grid_steps", 80)),
    )
    curve_df = prediction.evaluate_price_grid(
        product=product,
        candidate_prices=grid_prices,
        model=model,
        artifacts=artifacts,
    )

    chosen, explanation = _select_from_strategy(
        strategy=strategy,
        curve_df=curve_df,
        product=product,
        baseline=baseline,
        bounds=bounds,
        settings=settings,
    )

    rec_price = round(float(chosen["price"]), 2)
    # Enforce hard safety clamp on final output
    rec_price = round(float(np.clip(rec_price, bounds["hard_min"], bounds["hard_max"])), 2)

    price_diff = round(rec_price - curr_price, 2)
    pct_change = round((price_diff / max(curr_price, 0.01)) * 100.0, 2)
    comp_diff = round(rec_price - comp_price, 2)
    comp_diff_pct = round((comp_diff / max(comp_price, 0.01)) * 100.0, 2)

    curr_margin_pct = round(((curr_price - cost_price) / max(curr_price, 0.01)) * 100.0, 2)
    rec_margin_pct = round(((rec_price - cost_price) / max(rec_price, 0.01)) * 100.0, 2)

    est_rev = round(float(chosen["estimated_revenue"]), 2)
    est_prof = round(float(chosen["estimated_profit"]), 2)
    rev_lift = round(est_rev - float(baseline["estimated_revenue"]), 2)
    prof_lift = round(est_prof - float(baseline["estimated_profit"]), 2)

    if bounds["constraint_conflict"]:
        explanation += (
            " [Notice: Minimum profit margin floor exceeded administrator max price; "
            "margin protection took priority.]"
        )

    return {
        "product_id": str(product["product_id"]),
        "product_name": str(product["product_name"]),
        "product_category": str(product["product_category"]),
        "strategy": strategy,
        "cost_price": round(cost_price, 2),
        "current_price": round(curr_price, 2),
        "recommended_price": rec_price,
        "price_difference": price_diff,
        "pct_change": pct_change,
        "competitor_price": round(comp_price, 2),
        "competitor_diff": comp_diff,
        "competitor_diff_pct": comp_diff_pct,
        "available_stock": int(product["available_stock"]),
        "customer_ratings": float(product["customer_ratings"]),
        "discount_percentage": float(product["discount_percentage"]),
        "seasonal_info": str(product["seasonal_info"]),
        "current_predicted_demand": float(baseline["predicted_demand"]),
        "current_expected_sales": float(baseline["expected_sales"]),
        "current_revenue": float(baseline["estimated_revenue"]),
        "current_profit": float(baseline["estimated_profit"]),
        "current_margin_pct": curr_margin_pct,
        "predicted_demand": float(chosen["predicted_demand"]),
        "expected_sales": float(chosen["expected_sales"]),
        "estimated_revenue": est_rev,
        "estimated_profit": est_prof,
        "recommended_margin_pct": rec_margin_pct,
        "revenue_lift": rev_lift,
        "profit_lift": prof_lift,
        "bounds": bounds,
        "explanation": explanation,
        "curve_df": curve_df,
    }


def compare_all_strategies(
    product: dict[str, Any],
    settings: dict[str, Any] | None = None,
    model=None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all three pricing strategies on one product for side-by-side comparison."""
    if settings is None:
        settings = database.get_settings()
    if model is None or artifacts is None:
        model, artifacts = prediction.load_trained_pipeline()

    results = {}
    for strat in config.PRICING_STRATEGIES:
        results[strat] = optimize_product_price(
            product=product,
            strategy=strat,
            settings=settings,
            model=model,
            artifacts=artifacts,
        )
    return results


def optimize_portfolio(
    products_df: pd.DataFrame,
    strategy: str = "Profit Maximization",
    settings: dict[str, Any] | None = None,
    model=None,
    artifacts: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Optimize prices across an entire DataFrame of catalog products."""
    if products_df.empty:
        return pd.DataFrame()
    if settings is None:
        settings = database.get_settings()
    if model is None or artifacts is None:
        model, artifacts = prediction.load_trained_pipeline()

    records = []
    for _, row in products_df.iterrows():
        res = optimize_product_price(
            product=row.to_dict(),
            strategy=strategy,
            settings=settings,
            model=model,
            artifacts=artifacts,
        )
        res.pop("curve_df", None)
        res.pop("bounds", None)
        records.append(res)
    return pd.DataFrame(records)
