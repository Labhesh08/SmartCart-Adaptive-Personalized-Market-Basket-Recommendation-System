"""
Temporal Context Signal Calculation Module.

Calculates context similarity score between current purchase context
(hour of day, day of week, season/month) and product's historical purchase profile
strictly from training data.
"""

from typing import Dict, Tuple, Optional, Set
import pandas as pd
import numpy as np


class ContextCalculator:
    """
    Computes temporal context similarity for candidate product recommendations.
    """

    def __init__(self, train_df: Optional[pd.DataFrame] = None):
        self.product_hour_dist: Dict[str, Dict[int, float]] = {}
        self.product_dow_dist: Dict[str, Dict[int, float]] = {}
        self.product_month_dist: Dict[str, Dict[int, float]] = {}
        if train_df is not None:
            self.fit(train_df)

    def fit(self, train_df: pd.DataFrame) -> "ContextCalculator":
        """
        Extracts temporal context distributions for each product strictly from training data.
        """
        if train_df.empty or 'InvoiceDate' not in train_df.columns:
            return self

        df = train_df.copy()
        df['StockCode'] = df['StockCode'].astype(str)
        df['Hour'] = df['InvoiceDate'].dt.hour
        df['DOW'] = df['InvoiceDate'].dt.dayofweek
        df['Month'] = df['InvoiceDate'].dt.month

        # Hour distributions per product
        h_counts = df.groupby(['StockCode', 'Hour'])['InvoiceNo'].nunique().reset_index()
        for stock, group in h_counts.groupby('StockCode'):
            tot = group['InvoiceNo'].sum()
            self.product_hour_dist[stock] = {
                int(r.Hour): float(r.InvoiceNo / max(tot, 1)) for r in group.itertuples()
            }

        # Day-of-week distributions per product
        d_counts = df.groupby(['StockCode', 'DOW'])['InvoiceNo'].nunique().reset_index()
        for stock, group in d_counts.groupby('StockCode'):
            tot = group['InvoiceNo'].sum()
            self.product_dow_dist[stock] = {
                int(r.DOW): float(r.InvoiceNo / max(tot, 1)) for r in group.itertuples()
            }

        # Month distributions per product
        m_counts = df.groupby(['StockCode', 'Month'])['InvoiceNo'].nunique().reset_index()
        for stock, group in m_counts.groupby('StockCode'):
            tot = group['InvoiceNo'].sum()
            self.product_month_dist[stock] = {
                int(r.Month): float(r.InvoiceNo / max(tot, 1)) for r in group.itertuples()
            }

        return self

    def get_context_score(
        self,
        product_id: str,
        invoice_date: Optional[pd.Timestamp] = None
    ) -> float:
        """
        Calculates normalized context score in range [0.0, 1.0].
        If invoice_date is None, returns 0.5 (neutral context).
        """
        if invoice_date is None or pd.isna(invoice_date):
            return 0.5

        prod_str = str(product_id).strip()
        h = invoice_date.hour
        dow = invoice_date.dayofweek
        m = invoice_date.month

        h_score = self.product_hour_dist.get(prod_str, {}).get(h, 0.1)
        dow_score = self.product_dow_dist.get(prod_str, {}).get(dow, 0.1)
        m_score = self.product_month_dist.get(prod_str, {}).get(m, 0.1)

        # Average normalized context score
        ctx_score = (h_score + dow_score + m_score) / 3.0
        # Scale to [0.0, 1.0] with soft clipping
        return float(min(ctx_score * 3.0, 1.0))
