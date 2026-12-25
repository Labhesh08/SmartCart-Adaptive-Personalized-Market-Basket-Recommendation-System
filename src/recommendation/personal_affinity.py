"""
Personal Affinity Calculator Module.

Calculates customer-product historical purchasing affinity features strictly
from training transactions to avoid future data leakage.
"""

from typing import Dict, Any, Optional, Set, Tuple
import pandas as pd
import numpy as np


class PersonalAffinityCalculator:
    """
    Computes customer-specific product affinity features based on historical purchase history.
    """

    def __init__(self, train_df: Optional[pd.DataFrame] = None):
        """
        Initializes the calculator.
        
        Args:
            train_df (pd.DataFrame, optional): Training transactions DataFrame.
        """
        self.customer_product_affinity: Dict[Tuple[int, str], Dict[str, float]] = {}
        self.customer_total_baskets: Dict[int, int] = {}
        self.customer_purchased_items: Dict[int, Set[str]] = {}
        if train_df is not None:
            self.fit(train_df)

    def fit(self, train_df: pd.DataFrame) -> "PersonalAffinityCalculator":
        """
        Calculates personal affinity metrics strictly from training dataset.
        
        Args:
            train_df (pd.DataFrame): Training transactions DataFrame.
        """
        self.customer_product_affinity = {}
        self.customer_total_baskets = {}
        self.customer_purchased_items = {}

        if train_df.empty or 'CustomerID' not in train_df.columns:
            return self

        # Filter registered customers (valid CustomerID)
        valid_df = train_df[train_df['CustomerID'].notnull()].copy()
        valid_df['CustomerID'] = valid_df['CustomerID'].astype(int)
        valid_df['StockCode'] = valid_df['StockCode'].astype(str)

        # Total distinct baskets per customer
        cust_baskets = valid_df.groupby('CustomerID')['InvoiceNo'].nunique().to_dict()
        self.customer_total_baskets = cust_baskets

        # Customer-product distinct invoice counts & quantity sums
        cp_grouped = valid_df.groupby(['CustomerID', 'StockCode']).agg(
            baskets_count=('InvoiceNo', 'nunique'),
            total_qty=('Quantity', 'sum')
        ).reset_index()

        for row in cp_grouped.itertuples():
            cust_id = int(row.CustomerID)
            stock_code = str(row.StockCode)
            b_cnt = int(row.baskets_count)
            total_b = self.customer_total_baskets.get(cust_id, 1)

            # Affinity score = proportion of customer's historical baskets containing product
            affinity_score = float(b_cnt / max(total_b, 1))

            self.customer_product_affinity[(cust_id, stock_code)] = {
                'purchase_count': int(row.total_qty),
                'baskets_containing_product': b_cnt,
                'total_customer_baskets': total_b,
                'affinity_score': affinity_score
            }

            if cust_id not in self.customer_purchased_items:
                self.customer_purchased_items[cust_id] = set()
            self.customer_purchased_items[cust_id].add(stock_code)

        return self

    def get_affinity(self, customer_id: Optional[int], product_id: str) -> float:
        """
        Returns normalized personal affinity score for a given customer and product.
        
        Args:
            customer_id (int, optional): Registered customer ID.
            product_id (str): StockCode of product.
            
        Returns:
            float: Personal affinity score in range [0.0, 1.0].
        """
        if customer_id is None or pd.isna(customer_id):
            return 0.0
        key = (int(customer_id), str(product_id).strip())
        stats = self.customer_product_affinity.get(key)
        if stats is None:
            return 0.0
        return stats['affinity_score']

    def get_customer_history(self, customer_id: Optional[int]) -> Set[str]:
        """
        Returns set of products previously purchased by the customer.
        """
        if customer_id is None or pd.isna(customer_id):
            return set()
        return self.customer_purchased_items.get(int(customer_id), set())
