"""
Product Sales Insights Module.

Provides ranking and in-depth performance analysis for individual products
or overall product categories based on cleaned retail transactions.
"""

from typing import Any, Dict, List, Optional
import pandas as pd


def get_frequently_ordered_products(
    df: pd.DataFrame,
    top_k: int = 10,
    sort_by: str = "order_count",
) -> List[Dict[str, Any]]:
    """
    Get top products ranked by order frequency, units sold, or total revenue.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction records.
    top_k : int, default=10
        Number of top products to retrieve.
    sort_by : str, default='order_count'
        Metric to rank by: 'order_count', 'quantity', or 'revenue'.

    Returns
    -------
    list of dict
        Ranked list of product performance dictionaries.
    """
    if df.empty:
        return []

    # Map sort column
    valid_sorts = {
        "order_count": "order_count",
        "orders": "order_count",
        "quantity": "total_quantity",
        "units": "total_quantity",
        "revenue": "total_revenue",
    }
    sort_key = valid_sorts.get(sort_by.lower(), "order_count")

    # Aggregate by StockCode
    df_calc = df.copy()
    if "LineRevenue" not in df_calc.columns:
        df_calc["LineRevenue"] = df_calc["Quantity"] * df_calc["UnitPrice"]

    agg_df = (
        df_calc.groupby("StockCode")
        .agg(
            description=("Description", "first"),
            order_count=("InvoiceNo", "nunique"),
            total_quantity=("Quantity", "sum"),
            total_revenue=("LineRevenue", "sum"),
            avg_unit_price=("UnitPrice", "mean"),
        )
        .reset_index()
    )

    agg_df = agg_df.sort_values(by=sort_key, ascending=False).head(top_k)

    results = []
    for rank, (_, row) in enumerate(agg_df.iterrows(), start=1):
        results.append(
            {
                "rank": rank,
                "stock_code": str(row["StockCode"]),
                "description": str(row["description"]),
                "order_count": int(row["order_count"]),
                "total_quantity": int(row["total_quantity"]),
                "total_revenue": float(row["total_revenue"]),
                "avg_unit_price": float(row["avg_unit_price"]),
            }
        )

    return results


def get_product_sales_insight(
    df: pd.DataFrame,
    stock_code: str,
    products_df: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, Any]]:
    """
    Retrieve comprehensive sales metrics for a single product.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction records.
    stock_code : str
        StockCode of the item to inspect.
    products_df : pd.DataFrame, optional
        Pre-aggregated products table for fast metadata lookup.

    Returns
    -------
    dict or None
        Product performance details, or None if product is not found.
    """
    stock_code_clean = str(stock_code).strip().upper()
    prod_txs = df[df["StockCode"].astype(str).str.upper() == stock_code_clean]

    if prod_txs.empty:
        return None

    desc = prod_txs["Description"].dropna().iloc[0] if not prod_txs["Description"].dropna().empty else "Unknown Product"
    total_qty = int(prod_txs["Quantity"].sum())
    order_count = int(prod_txs["InvoiceNo"].nunique())
    customer_count = int(prod_txs["CustomerID"].dropna().nunique())
    
    line_rev = prod_txs["Quantity"] * prod_txs["UnitPrice"]
    total_revenue = float(line_rev.sum())
    avg_price = float(prod_txs["UnitPrice"].mean())

    dates = pd.to_datetime(prod_txs["InvoiceDate"])
    first_date = str(dates.min().strftime("%Y-%m-%d"))
    last_date = str(dates.max().strftime("%Y-%m-%d"))

    # Recent demand analysis (last 90 days of available dataset)
    dataset_max_date = pd.to_datetime(df["InvoiceDate"]).max()
    cutoff_date = dataset_max_date - pd.Timedelta(days=90)
    
    recent_txs = prod_txs[pd.to_datetime(prod_txs["InvoiceDate"]) >= cutoff_date]
    recent_qty = int(recent_txs["Quantity"].sum())
    recent_orders = int(recent_txs["InvoiceNo"].nunique())

    # Top purchasing countries
    top_countries = (
        prod_txs.groupby("Country")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(3)
        .to_dict()
    )

    return {
        "stock_code": stock_code_clean,
        "description": desc,
        "total_quantity": total_qty,
        "order_count": order_count,
        "customer_count": customer_count,
        "total_revenue": total_revenue,
        "avg_unit_price": avg_price,
        "first_purchase_date": first_date,
        "last_purchase_date": last_date,
        "recent_90d_quantity": recent_qty,
        "recent_90d_orders": recent_orders,
        "top_countries": top_countries,
    }
