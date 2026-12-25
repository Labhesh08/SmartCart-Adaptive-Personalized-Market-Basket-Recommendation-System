"""
Overall Shop Statistics Module.

Computes high-level business KPIs directly from cleaned retail transaction data:
- Total orders, unique customers, unique products, total units sold, total revenue
- Average order value (AOV) and average items per order
- Multi-product order metrics
- Customer retention (repeat vs. one-time customers)
- Geographic breakdown (top countries by orders and revenue)
- Date range covered by the dataset
"""

from typing import Any, Dict
import pandas as pd


def compute_overall_statistics(
    df: pd.DataFrame,
    customer_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive business KPIs from transaction DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction records with columns ['InvoiceNo', 'StockCode', 'Quantity',
        'UnitPrice', 'CustomerID', 'Country', 'InvoiceDate'].
    customer_df : pd.DataFrame, optional
        Pre-aggregated customer summary DataFrame. If None, customer metrics are computed from df.

    Returns
    -------
    dict
        Dictionary containing overall store performance metrics.
    """
    if df.empty:
        return {
            "total_orders": 0,
            "total_customers": 0,
            "total_products": 0,
            "total_units_sold": 0,
            "total_revenue": 0.0,
            "avg_order_value": 0.0,
            "avg_units_per_order": 0.0,
            "avg_distinct_items_per_order": 0.0,
            "multi_product_orders_count": 0,
            "multi_product_orders_pct": 0.0,
            "repeat_customers_count": 0,
            "repeat_customers_pct": 0.0,
            "one_time_customers_count": 0,
            "one_time_customers_pct": 0.0,
            "top_countries_by_orders": [],
            "top_countries_by_revenue": [],
            "date_range_start": "N/A",
            "date_range_end": "N/A",
        }

    # Revenue calculation per transaction line
    if "LineRevenue" not in df.columns:
        line_revenue = df["Quantity"] * df["UnitPrice"]
    else:
        line_revenue = df["LineRevenue"]

    total_orders = int(df["InvoiceNo"].nunique())
    total_customers = int(df["CustomerID"].dropna().nunique())
    total_products = int(df["StockCode"].nunique())
    total_units_sold = int(df["Quantity"].sum())
    total_revenue = float(line_revenue.sum())

    avg_order_value = total_revenue / total_orders if total_orders > 0 else 0.0
    avg_units_per_order = total_units_sold / total_orders if total_orders > 0 else 0.0

    # Multi-product order analysis
    items_per_order = df.groupby("InvoiceNo")["StockCode"].nunique()
    avg_distinct_items_per_order = float(items_per_order.mean()) if not items_per_order.empty else 0.0
    multi_product_orders_count = int((items_per_order > 1).sum())
    multi_product_orders_pct = (
        (multi_product_orders_count / total_orders * 100.0) if total_orders > 0 else 0.0
    )

    # Customer loyalty analysis (Repeat vs One-time)
    if customer_df is not None and "total_transactions" in customer_df.columns:
        cust_orders = customer_df["total_transactions"]
        repeat_customers_count = int((cust_orders > 1).sum())
        one_time_customers_count = int((cust_orders == 1).sum())
        valid_cust_total = len(customer_df)
    else:
        cust_order_counts = df.dropna(subset=["CustomerID"]).groupby("CustomerID")["InvoiceNo"].nunique()
        repeat_customers_count = int((cust_order_counts > 1).sum())
        one_time_customers_count = int((cust_order_counts == 1).sum())
        valid_cust_total = len(cust_order_counts)

    repeat_customers_pct = (
        (repeat_customers_count / valid_cust_total * 100.0) if valid_cust_total > 0 else 0.0
    )
    one_time_customers_pct = (
        (one_time_customers_count / valid_cust_total * 100.0) if valid_cust_total > 0 else 0.0
    )

    # Geographic breakdown
    orders_by_country = (
        df.groupby("Country")["InvoiceNo"]
        .nunique()
        .sort_values(ascending=False)
        .head(5)
    )
    top_countries_by_orders = [
        {"country": country, "orders": int(cnt), "pct": float(cnt / total_orders * 100.0) if total_orders > 0 else 0.0}
        for country, cnt in orders_by_country.items()
    ]

    df_rev_temp = df.assign(_rev=line_revenue)
    rev_by_country = (
        df_rev_temp.groupby("Country")["_rev"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
    )
    top_countries_by_revenue = [
        {"country": country, "revenue": float(rev), "pct": float(rev / total_revenue * 100.0) if total_revenue > 0 else 0.0}
        for country, rev in rev_by_country.items()
    ]

    # Date range
    if "InvoiceDate" in df.columns:
        dates = pd.to_datetime(df["InvoiceDate"])
        date_range_start = str(dates.min().strftime("%Y-%m-%d"))
        date_range_end = str(dates.max().strftime("%Y-%m-%d"))
    else:
        date_range_start = "N/A"
        date_range_end = "N/A"

    return {
        "total_orders": total_orders,
        "total_customers": total_customers,
        "total_products": total_products,
        "total_units_sold": total_units_sold,
        "total_revenue": total_revenue,
        "avg_order_value": avg_order_value,
        "avg_units_per_order": avg_units_per_order,
        "avg_distinct_items_per_order": avg_distinct_items_per_order,
        "multi_product_orders_count": multi_product_orders_count,
        "multi_product_orders_pct": multi_product_orders_pct,
        "repeat_customers_count": repeat_customers_count,
        "repeat_customers_pct": repeat_customers_pct,
        "one_time_customers_count": one_time_customers_count,
        "one_time_customers_pct": one_time_customers_pct,
        "top_countries_by_orders": top_countries_by_orders,
        "top_countries_by_revenue": top_countries_by_revenue,
        "date_range_start": date_range_start,
        "date_range_end": date_range_end,
    }
