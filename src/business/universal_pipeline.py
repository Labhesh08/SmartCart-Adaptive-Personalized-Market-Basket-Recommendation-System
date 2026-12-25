"""
Universal Dataset Pipeline & Dynamic Ingestion Module.

Allows loading, validating, cleaning, aggregating, and generating FP-growth association rules
from ANY uploaded retail or transaction dataset (CSV, Excel, Parquet).
Includes smart column auto-detection and on-the-fly model re-initialization.
"""

import io
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src.preprocessing.category_infer import infer_category
from src.recommendation.adaptive_ranker import AdaptiveRanker
from src.recommendation.baseline_popularity import PopularityRecommender
from src.recommendation.complementarity import ComplementarityCalculator
from src.recommendation.personal_affinity import PersonalAffinityCalculator
from src.recommendation.personalized_mba import PersonalizedMBARecommender
from src.recommendation.recency import RecencyCalculator
from src.recommendation.redundancy import RedundancyPenaltyCalculator
from src.utils.config import SERVICE_CODES

logger = logging.getLogger(__name__)

# Canonical column definitions and their common real-world synonyms
CANONICAL_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

COLUMN_SYNONYMS: Dict[str, List[str]] = {
    "InvoiceNo": [
        "invoiceno", "invoice_no", "invoice", "invoicenumber", "order_id",
        "orderid", "transaction_id", "transactionid", "receipt_id", "receipt",
        "bill_no", "order_number", "trans_id", "id", "billno"
    ],
    "StockCode": [
        "stockcode", "stock_code", "product_id", "productid", "item_id",
        "itemid", "sku", "item_code", "itemcode", "code", "product_code",
        "article_id", "prod_id", "item"
    ],
    "Description": [
        "description", "desc", "product_name", "productname", "item_name",
        "itemname", "product_title", "title", "name", "item_description",
        "product", "product_desc", "details"
    ],
    "Quantity": [
        "quantity", "qty", "count", "units", "quantity_sold", "amount",
        "volume", "items_count", "sales_qty", "qty_ordered"
    ],
    "InvoiceDate": [
        "invoicedate", "invoice_date", "date", "timestamp", "transaction_date",
        "order_date", "created_at", "datetime", "time", "date_time", "order_time"
    ],
    "UnitPrice": [
        "unitprice", "unit_price", "price", "rate", "cost", "item_price",
        "selling_price", "unit_cost", "product_price", "amount_per_unit"
    ],
    "CustomerID": [
        "customerid", "customer_id", "cust_id", "user_id", "userid",
        "client_id", "account_id", "buyer_id", "member_id", "shopper_id"
    ],
    "Country": [
        "country", "region", "location", "market", "state", "nation", "store_location"
    ],
}


def detect_column_mapping(df_columns: List[str]) -> Dict[str, Optional[str]]:
    """
    Automatically detects best-matching columns from raw column names.
    Returns mapping from Canonical Column Name -> Raw Column Name (or None if missing).
    """
    normalized_cols = {re.sub(r'[^a-z0-9]', '', str(c).lower()): str(c) for c in df_columns}
    raw_col_lower = {str(c).lower().strip(): str(c) for c in df_columns}
    mapping: Dict[str, Optional[str]] = {}

    assigned_raw_cols: Set[str] = set()

    for canon, synonyms in COLUMN_SYNONYMS.items():
        matched_raw = None

        # 1. Exact match with canonical name
        canon_norm = re.sub(r'[^a-z0-9]', '', canon.lower())
        if canon_norm in normalized_cols:
            matched_raw = normalized_cols[canon_norm]

        # 2. Check synonyms
        if not matched_raw:
            for syn in synonyms:
                syn_norm = re.sub(r'[^a-z0-9]', '', syn)
                if syn_norm in normalized_cols:
                    matched_raw = normalized_cols[syn_norm]
                    break

        # 3. Substring check
        if not matched_raw:
            for raw_norm, orig in normalized_cols.items():
                if orig not in assigned_raw_cols:
                    if canon_norm in raw_norm or any(s in raw_norm for s in synonyms[:4]):
                        matched_raw = orig
                        break

        if matched_raw and matched_raw not in assigned_raw_cols:
            mapping[canon] = matched_raw
            assigned_raw_cols.add(matched_raw)
        else:
            mapping[canon] = None

    return mapping


def parse_uploaded_file(uploaded_file, max_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Parses an uploaded file (Streamlit UploadedFile or local path/bytes) into a pandas DataFrame.
    Supports CSV, Excel (.xlsx, .xls), and Parquet.
    """
    filename = getattr(uploaded_file, "name", str(uploaded_file)).lower()

    if hasattr(uploaded_file, "read"):
        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        buffer = io.BytesIO(file_bytes)
    elif isinstance(uploaded_file, (str, Path)):
        buffer = uploaded_file
    else:
        buffer = io.BytesIO(uploaded_file)

    if filename.endswith(".csv") or filename.endswith(".txt"):
        try:
            return pd.read_csv(buffer, nrows=max_rows, encoding="utf-8")
        except UnicodeDecodeError:
            if hasattr(buffer, "seek"):
                buffer.seek(0)
            return pd.read_csv(buffer, nrows=max_rows, encoding="latin1")
    elif filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer, nrows=max_rows)
    elif filename.endswith(".parquet"):
        return pd.read_parquet(buffer)
    else:
        # Default try CSV then Excel
        try:
            if hasattr(buffer, "seek"):
                buffer.seek(0)
            return pd.read_csv(buffer, nrows=max_rows)
        except Exception:
            if hasattr(buffer, "seek"):
                buffer.seek(0)
            return pd.read_excel(buffer, nrows=max_rows)


def process_universal_dataset(
    raw_df: pd.DataFrame,
    column_mapping: Dict[str, Optional[str]],
    min_support: float = 0.01,
    min_confidence: float = 0.10,
    dataset_name: str = "Uploaded Dataset",
) -> Dict[str, Any]:
    """
    Takes any raw dataframe and user column mappings, cleans and standardizes it,
    builds product features, customer features, and mines association rules.
    Returns a unified dataset dictionary ready for immediate dashboard & customer UI usage.
    """
    start_time = time.time()
    df = pd.DataFrame()

    # 1. Map columns into canonical names
    for canon, raw_col in column_mapping.items():
        if raw_col and raw_col in raw_df.columns:
            df[canon] = raw_df[raw_col]

    # 2. Synthesize missing columns gracefully
    total_raw_rows = len(raw_df)

    # InvoiceNo
    if "InvoiceNo" not in df.columns or df["InvoiceNo"].isnull().all():
        df["InvoiceNo"] = [f"INV{i//5 + 1:06d}" for i in range(total_raw_rows)]
    else:
        df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()

    # StockCode & Description
    has_stock = "StockCode" in df.columns and not df["StockCode"].isnull().all()
    has_desc = "Description" in df.columns and not df["Description"].isnull().all()

    if has_stock and not has_desc:
        df["Description"] = df["StockCode"].astype(str).str.strip()
    elif has_desc and not has_stock:
        # Generate SKU from description
        df["StockCode"] = (
            df["Description"]
            .astype(str)
            .str.strip()
            .apply(lambda s: re.sub(r'[^A-Za-z0-9]', '', s)[:10].upper() or "ITEM01")
        )
    elif not has_stock and not has_desc:
        df["StockCode"] = [f"SKU_{i%500:04d}" for i in range(total_raw_rows)]
        df["Description"] = [f"Product Item #{i%500:04d}" for i in range(total_raw_rows)]

    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Description"] = (
        df["Description"]
        .astype(str)
        .str.strip()
        .str.upper()
        .apply(lambda x: re.sub(r'\s+', ' ', x))
    )

    # Quantity
    if "Quantity" not in df.columns:
        df["Quantity"] = 1.0
    else:
        df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(1.0)

    # UnitPrice
    if "UnitPrice" not in df.columns:
        df["UnitPrice"] = 9.99
    else:
        df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce").fillna(9.99)

    # InvoiceDate
    if "InvoiceDate" not in df.columns:
        # Generate reasonable dates
        base_date = pd.Timestamp.now() - pd.Timedelta(days=365)
        df["InvoiceDate"] = [base_date + pd.Timedelta(hours=i * 2) for i in range(total_raw_rows)]
    else:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
        # Fill missing dates with mean or recent
        if df["InvoiceDate"].isnull().any():
            valid_min = df["InvoiceDate"].min() or pd.Timestamp("2024-01-01")
            df["InvoiceDate"] = df["InvoiceDate"].fillna(valid_min)

    # CustomerID
    if "CustomerID" not in df.columns or df["CustomerID"].isnull().all():
        # Derive customer ID from InvoiceNo or index
        df["CustomerID"] = (df["InvoiceNo"].astype("category").cat.codes % 1000) + 10000
    else:
        # Convert valid numeric IDs to clean integers/strings
        df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")

    # Country
    if "Country" not in df.columns:
        df["Country"] = "Domestic"
    else:
        df["Country"] = df["Country"].fillna("Domestic").astype(str)

    # 3. Clean records: Remove cancellations, <=0 quantity, <=0 price
    cancellation_mask = df["InvoiceNo"].astype(str).str.startswith("C", na=False)
    valid_qty_mask = df["Quantity"] > 0
    valid_price_mask = df["UnitPrice"] > 0
    non_service_mask = ~df["StockCode"].isin(SERVICE_CODES)

    clean_mask = (~cancellation_mask) & valid_qty_mask & valid_price_mask & non_service_mask
    df_cleaned = df[clean_mask].copy()

    if df_cleaned.empty:
        # Fallback if filters were too strict
        df_cleaned = df[df["Quantity"] > 0].copy()
        if df_cleaned.empty:
            df_cleaned = df.copy()
            df_cleaned["Quantity"] = df_cleaned["Quantity"].abs().clip(lower=1)
            df_cleaned["UnitPrice"] = df_cleaned["UnitPrice"].abs().clip(lower=0.5)

    df_cleaned["LineRevenue"] = df_cleaned["Quantity"] * df_cleaned["UnitPrice"]

    # Build canonical Description lookup dictionary
    code_desc_mapping = (
        df_cleaned.groupby(["StockCode", "Description"])
        .size()
        .reset_index(name="count")
        .sort_values(["StockCode", "count"], ascending=[True, False])
    )
    desc_map: Dict[str, str] = (
        code_desc_mapping.drop_duplicates(subset=["StockCode"], keep="first")
        .set_index("StockCode")["Description"]
        .to_dict()
    )
    df_cleaned["Description"] = df_cleaned["StockCode"].map(desc_map).fillna(df_cleaned["Description"])

    # 4. Build Product Features & Category Inference
    product_group = df_cleaned.groupby(["StockCode", "Description"])
    products_df = product_group.agg(
        total_quantity=("Quantity", "sum"),
        total_revenue=("LineRevenue", "sum"),
        number_of_transactions=("InvoiceNo", "nunique"),
        order_count=("InvoiceNo", "nunique"),
        number_of_customers=("CustomerID", lambda x: x.dropna().nunique()),
        average_unit_price=("UnitPrice", "mean"),
        first_purchase_date=("InvoiceDate", "min"),
        last_purchase_date=("InvoiceDate", "max"),
    ).reset_index()

    categories_and_sources = products_df["Description"].apply(infer_category)
    products_df["category"] = [cat for cat, _ in categories_and_sources]
    products_df["inferred_category"] = products_df["category"]
    products_df["category_source"] = [src for _, src in categories_and_sources]
    products_df = products_df.sort_values("total_revenue", ascending=False).reset_index(drop=True)

    # 5. Build Customer Summary & Customer Product History
    df_cust = df_cleaned.dropna(subset=["CustomerID"]).copy()
    if not df_cust.empty:
        df_cust["CustomerID"] = df_cust["CustomerID"].astype(int)
        max_dataset_date = df_cleaned["InvoiceDate"].max()

        customers_df = df_cust.groupby("CustomerID").agg(
            total_transactions=("InvoiceNo", "nunique"),
            total_items=("Quantity", "sum"),
            total_spend=("LineRevenue", "sum"),
            unique_products=("StockCode", "nunique"),
            first_purchase_date=("InvoiceDate", "min"),
            last_purchase_date=("InvoiceDate", "max"),
        ).reset_index()

        customers_df["days_since_last_transaction"] = (
            (max_dataset_date - customers_df["last_purchase_date"]).dt.total_seconds() / (24 * 3600)
        ).round(2)
        customers_df["recency_days"] = customers_df["days_since_last_transaction"]
        customers_df["order_count"] = customers_df["total_transactions"]
        customers_df = customers_df.sort_values("total_spend", ascending=False).reset_index(drop=True)

        cust_history_df = df_cust.groupby(["CustomerID", "StockCode"]).agg(
            purchase_count=("InvoiceNo", "nunique"),
            total_quantity=("Quantity", "sum"),
            total_spend=("LineRevenue", "sum"),
            first_purchase_date=("InvoiceDate", "min"),
            last_purchase_date=("InvoiceDate", "max"),
        ).reset_index()
    else:
        customers_df = pd.DataFrame(columns=[
            "CustomerID", "total_transactions", "total_items", "total_spend",
            "unique_products", "days_since_last_transaction", "recency_days"
        ])
        cust_history_df = pd.DataFrame(columns=[
            "CustomerID", "StockCode", "purchase_count", "total_quantity", "total_spend"
        ])

    # 6. Mine Association Rules with Adaptive FP-Growth
    rules_df = mine_association_rules_adaptive(
        df_cleaned,
        initial_min_support=min_support,
        min_confidence=min_confidence,
    )

    process_time = round(time.time() - start_time, 2)

    return {
        "dataset_name": dataset_name,
        "df": df_cleaned,
        "products_df": products_df,
        "customers_df": customers_df,
        "cust_history_df": cust_history_df,
        "rules_df": rules_df,
        "desc_map": desc_map,
        "total_rows": len(df_cleaned),
        "total_invoices": df_cleaned["InvoiceNo"].nunique(),
        "total_products": df_cleaned["StockCode"].nunique(),
        "total_customers": df_cleaned["CustomerID"].dropna().nunique(),
        "process_time_sec": process_time,
    }


def mine_association_rules_adaptive(
    df_tx: pd.DataFrame,
    initial_min_support: float = 0.01,
    min_confidence: float = 0.10,
    target_min_rules: int = 15,
) -> pd.DataFrame:
    """
    Builds one-hot basket matrix and executes FP-Growth.
    If few rules are found, adaptively relaxes min_support so cross-selling combos are generated.
    """
    # Filter to transactions with at least 2 distinct items for rule mining
    item_counts = df_tx.groupby("InvoiceNo")["StockCode"].nunique()
    multi_baskets = item_counts[item_counts >= 2].index

    if len(multi_baskets) == 0:
        logger.warning("No multi-item baskets found in dataset. Returning empty rules DataFrame.")
        return pd.DataFrame()

    df_multi = df_tx[df_tx["InvoiceNo"].isin(multi_baskets)]

    # Limit products to top 1,500 active products if dataset is very large to prevent OOM
    if df_multi["StockCode"].nunique() > 1500:
        top_skus = df_multi["StockCode"].value_counts().head(1200).index
        df_multi = df_multi[df_multi["StockCode"].isin(top_skus)]

    basket_matrix = (
        df_multi.groupby(["InvoiceNo", "StockCode"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .astype(bool)
    )

    support_levels = [initial_min_support, 0.008, 0.005, 0.003, 0.002, 0.001]
    # If small dataset (< 500 orders), adjust support levels higher
    if len(basket_matrix) < 500:
        support_levels = [0.05, 0.03, 0.02, 0.015, 0.01]

    rules_df = pd.DataFrame()

    for supp in support_levels:
        try:
            freq_itemsets = fpgrowth(basket_matrix, min_support=supp, use_colnames=True)
            if len(freq_itemsets) > 0:
                rules = association_rules(
                    freq_itemsets,
                    metric="confidence",
                    min_threshold=min_confidence,
                )
                if len(rules) >= target_min_rules:
                    rules_df = rules
                    break
                elif len(rules) > 0 and rules_df.empty:
                    rules_df = rules
        except Exception as e:
            logger.warning(f"FP-Growth attempt at support {supp} raised: {e}")
            continue

    if rules_df.empty:
        return pd.DataFrame(columns=[
            "antecedent_str", "consequent_str", "antecedent_set", "consequent_set",
            "support", "confidence", "lift", "antecedent_len", "consequent_len"
        ])

    # Format strings and sets
    rules_df["antecedent_len"] = rules_df["antecedents"].apply(len)
    rules_df["consequent_len"] = rules_df["consequents"].apply(len)
    rules_df["rule_length"] = rules_df["antecedent_len"] + rules_df["consequent_len"]
    rules_df["antecedent_str"] = rules_df["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
    rules_df["consequent_str"] = rules_df["consequents"].apply(lambda x: ", ".join(sorted(list(x))))
    rules_df["antecedent_set"] = rules_df["antecedents"].apply(lambda x: set(x))
    rules_df["consequent_set"] = rules_df["consequents"].apply(lambda x: set(x))

    # Drop frozenset columns if persisting
    rules_df = rules_df.sort_values("lift", ascending=False).reset_index(drop=True)
    return rules_df


def build_recommender_from_bundle(bundle: Dict[str, Any]) -> PersonalizedMBARecommender:
    """
    Initializes a full PersonalizedMBARecommender instance from an active dataset bundle.
    """
    df_clean = bundle["df"]
    products_df = bundle["products_df"]
    rules_df = bundle["rules_df"]
    desc_map = bundle["desc_map"]

    # Product category map
    if "category" in products_df.columns:
        cat_map = products_df.set_index("StockCode")["category"].to_dict()
    else:
        cat_map = {str(k): infer_category(v)[0] for k, v in desc_map.items()}

    # ML Calculators
    pop_rec = PopularityRecommender(df_clean)
    aff_calc = PersonalAffinityCalculator(df_clean)
    rec_calc = RecencyCalculator(df_clean, lambda_decay=0.05)
    comp_calc = ComplementarityCalculator(product_category_map=cat_map, train_df=df_clean)
    red_calc = RedundancyPenaltyCalculator(product_category_map=cat_map)

    recommender = PersonalizedMBARecommender(
        rules_df=rules_df,
        popularity_recommender=pop_rec,
        affinity_calculator=aff_calc,
        recency_calculator=rec_calc,
        complementarity_calculator=comp_calc,
        redundancy_calculator=red_calc,
        product_desc_map=desc_map,
        min_support=0.005,
        min_confidence=0.10,
        min_lift=1.00,
        weights={
            "w_assoc": 0.45,
            "w_personal": 0.25,
            "w_recency": 0.15,
            "w_comp": 0.10,
            "w_redundancy": 0.05,
        },
        lambda_decay=0.05,
    )
    return recommender
