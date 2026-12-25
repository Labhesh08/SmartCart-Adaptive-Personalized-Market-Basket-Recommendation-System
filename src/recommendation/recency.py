"""
Recency Exponential Decay Calculation Module.

Calculates recency decay score: RecencyScore = exp(-lambda * days_since_last_purchase)
strictly from historical training transactions.
"""

from typing import Dict, Tuple, Optional
import pandas as pd
import numpy as np


class RecencyCalculator:
    """
    Computes exponential recency decay score based on customer's last purchase date for a product.
    """

    def __init__(self, train_df: Optional[pd.DataFrame] = None, lambda_decay: float = 0.01):
        """
        Initializes the RecencyCalculator.
        
        Args:
            train_df (pd.DataFrame, optional): Training dataset.
            lambda_decay (float): Exponential decay rate hyperparameter.
        """
        self.lambda_decay = lambda_decay
        self.customer_product_last_date: Dict[Tuple[int, str], pd.Timestamp] = {}
        self.reference_date: pd.Timestamp = pd.Timestamp("2011-10-01")
        if train_df is not None:
            self.fit(train_df, lambda_decay)

    def fit(self, train_df: pd.DataFrame, lambda_decay: float = 0.01) -> "RecencyCalculator":
        """
        Extracts last purchase dates for customer-product pairs strictly from training data.
        
        Args:
            train_df (pd.DataFrame): Training transactions DataFrame.
            lambda_decay (float): Decay factor.
        """
        self.lambda_decay = lambda_decay
        self.customer_product_last_date = {}

        if train_df.empty or 'CustomerID' not in train_df.columns:
            return self

        # Reference cutoff date = maximum date in training data
        self.reference_date = train_df['InvoiceDate'].max()

        valid_df = train_df[train_df['CustomerID'].notnull()].copy()
        valid_df['CustomerID'] = valid_df['CustomerID'].astype(int)
        valid_df['StockCode'] = valid_df['StockCode'].astype(str)

        # Get maximum InvoiceDate per (CustomerID, StockCode)
        cp_last = valid_df.groupby(['CustomerID', 'StockCode'])['InvoiceDate'].max().reset_index()

        for row in cp_last.itertuples():
            cust_id = int(row.CustomerID)
            stock_code = str(row.StockCode)
            last_dt = pd.Timestamp(row.InvoiceDate)
            self.customer_product_last_date[(cust_id, stock_code)] = last_dt

        return self

    def get_recency_score(
        self,
        customer_id: Optional[int],
        product_id: str,
        lambda_override: Optional[float] = None
    ) -> float:
        """
        Returns exponential recency decay score for customer and product.
        
        Args:
            customer_id (int, optional): Customer ID.
            product_id (str): StockCode of candidate item.
            lambda_override (float, optional): Override lambda decay factor.
            
        Returns:
            float: Recency score in range (0.0, 1.0]. Returns 0.0 if item was never purchased.
        """
        if customer_id is None or pd.isna(customer_id):
            return 0.0
            
        key = (int(customer_id), str(product_id).strip())
        last_date = self.customer_product_last_date.get(key)
        if last_date is None:
            return 0.0

        lam = lambda_override if lambda_override is not None else self.lambda_decay
        days_since = max((self.reference_date - last_date).days, 0)
        return float(np.exp(-lam * days_since))
