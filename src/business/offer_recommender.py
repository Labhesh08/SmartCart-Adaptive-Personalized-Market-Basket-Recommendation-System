"""
Promotional Offer & Clearance Recommender Module.

Identifies products experiencing significant demand velocity decline between historical
and recent periods to recommend targeted promotions and re-engagement offers.

Note:
This module relies strictly on observable transaction demand velocity. It does NOT invent
fake warehouse stock, expiry dates, or supplier cost margins.
"""

from typing import Any, Dict, List, Optional
import pandas as pd


def get_products_suitable_for_offers(
    df: pd.DataFrame,
    recent_days: int = 90,
    min_historical_orders: int = 15,
    demand_drop_threshold: float = 0.50,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Identify products with strong historical volume but significant recent demand slowdown.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction records.
    recent_days : int, default=90
        Number of days at the tail end of the dataset to define the 'recent' period.
    min_historical_orders : int, default=15
        Minimum historical order threshold to filter out low-volume one-off items.
    demand_drop_threshold : float, default=0.50
        Velocity ratio threshold (recent_monthly_orders / historical_monthly_orders) below which
        an offer is suggested. E.g., 0.50 means a 50%+ drop in monthly ordering frequency.
    top_k : int, default=10
        Maximum number of offer recommendations to return.

    Returns
    -------
    list of dict
        Candidate products for promotional offers with explainable rationale.
    """
    if df.empty or "InvoiceDate" not in df.columns:
        return []

    df_calc = df.copy()
    df_calc["InvoiceDate"] = pd.to_datetime(df_calc["InvoiceDate"])

    max_date = df_calc["InvoiceDate"].max()
    min_date = df_calc["InvoiceDate"].min()
    total_days = (max_date - min_date).days

    if total_days <= recent_days:
        # Not enough historical span to split reliably
        recent_days = max(1, total_days // 3)

    cutoff_date = max_date - pd.Timedelta(days=recent_days)
    historical_days = max(1, (cutoff_date - min_date).days)

    historical_df = df_calc[df_calc["InvoiceDate"] < cutoff_date]
    recent_df = df_calc[df_calc["InvoiceDate"] >= cutoff_date]

    if historical_df.empty or recent_df.empty:
        return []

    # Calculate revenue for sub-periods
    historical_df = historical_df.copy()
    if "LineRevenue" not in historical_df.columns:
        historical_df["LineRevenue"] = historical_df["Quantity"] * historical_df["UnitPrice"]

    recent_df = recent_df.copy()
    if "LineRevenue" not in recent_df.columns:
        recent_df["LineRevenue"] = recent_df["Quantity"] * recent_df["UnitPrice"]

    # Historical demand metrics per product
    hist_agg = (
        historical_df.groupby("StockCode")
        .agg(
            description=("Description", "first"),
            hist_orders=("InvoiceNo", "nunique"),
            hist_units=("Quantity", "sum"),
            hist_revenue=("LineRevenue", "sum"),
            avg_price=("UnitPrice", "mean"),
            last_hist_date=("InvoiceDate", "max"),
        )
        .reset_index()
    )

    # Filter for products with proven historical demand
    hist_agg = hist_agg[hist_agg["hist_orders"] >= min_historical_orders].copy()

    if hist_agg.empty:
        return []

    # Recent demand metrics per product
    rec_agg = (
        recent_df.groupby("StockCode")
        .agg(
            rec_orders=("InvoiceNo", "nunique"),
            rec_units=("Quantity", "sum"),
            rec_revenue=("LineRevenue", "sum"),
            last_rec_date=("InvoiceDate", "max"),
        )
        .reset_index()
    )

    merged = pd.merge(hist_agg, rec_agg, on="StockCode", how="left")
    merged["rec_orders"] = merged["rec_orders"].fillna(0).astype(int)
    merged["rec_units"] = merged["rec_units"].fillna(0).astype(int)
    merged["rec_revenue"] = merged["rec_revenue"].fillna(0.0).astype(float)

    # Convert counts to monthly velocity (30 days/month)
    hist_months = historical_days / 30.0
    rec_months = recent_days / 30.0

    merged["hist_monthly_orders"] = merged["hist_orders"] / hist_months
    merged["rec_monthly_orders"] = merged["rec_orders"] / rec_months

    # Velocity ratio: recent / historical
    merged["velocity_ratio"] = merged["rec_monthly_orders"] / (merged["hist_monthly_orders"] + 1e-6)
    merged["demand_drop_pct"] = (1.0 - merged["velocity_ratio"]).clip(lower=0.0, upper=1.0) * 100.0

    # Filter candidates where velocity ratio is below threshold (e.g. demand drop >= 50%)
    candidates = merged[merged["velocity_ratio"] <= demand_drop_threshold].copy()

    # Prioritize candidates with highest historical volume that experienced steepest drop
    candidates["priority_score"] = candidates["hist_orders"] * (1.0 - candidates["velocity_ratio"])
    candidates = candidates.sort_values(by="priority_score", ascending=False).head(top_k)

    results = []
    for rank, (_, row) in enumerate(candidates.iterrows(), start=1):
        stock_code = str(row["StockCode"])
        desc = str(row["description"])
        hist_ords = int(row["hist_orders"])
        rec_ords = int(row["rec_orders"])
        hist_rev = float(row["hist_revenue"])
        rec_rev = float(row["rec_revenue"])
        drop_pct = float(row["demand_drop_pct"])
        avg_price = float(row["avg_price"])

        trend = "Dormant" if rec_ords == 0 else "Declining"
        reason = (
            "Historically popular product with zero recent demand in the last 90 days."
            if rec_ords == 0
            else f"Historically popular product with {drop_pct:.1f}% reduced recent ordering velocity."
        )

        # Determine suggested promotional strategy
        if rec_ords == 0:
            strategy = (
                "Dormant Demand: Zero orders in last 90 days despite high historical popularity. "
                "Recommend 'We Miss You' re-engagement campaign or 25% clearance discount."
            )
        elif drop_pct >= 70.0:
            strategy = (
                f"Severe Demand Drop (-{drop_pct:.1f}%): Consider a limited-time flash discount (15-20%) "
                "or bundle as a secondary item with high-volume complementary goods."
            )
        else:
            strategy = (
                f"Moderate Demand Slowdown (-{drop_pct:.1f}%): Feature in targeted email newsletter "
                "or offer 'Buy 2 Get 10% Off' volume tier."
            )

        results.append(
            {
                "rank": rank,
                "stock_code": stock_code,
                "description": desc,
                "historical_orders": hist_ords,
                "recent_orders": rec_ords,
                "historical_revenue": hist_rev,
                "recent_revenue": rec_rev,
                "historical_monthly_velocity": float(row["hist_monthly_orders"]),
                "recent_monthly_velocity": float(row["rec_monthly_orders"]),
                "demand_drop_pct": drop_pct,
                "demand_change_pct": -drop_pct,
                "trend": trend,
                "reason": reason,
                "avg_unit_price": avg_price,
                "suggested_strategy": strategy,
                "disclaimer": (
                    "This product may be considered for a promotional offer based on its historical "
                    "and recent demand pattern (observable transaction velocity)."
                ),
            }
        )

    return results
