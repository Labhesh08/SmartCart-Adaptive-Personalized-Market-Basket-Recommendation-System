"""
Recommendation Evaluation Engine for Phase 6 Market Basket Baselines.

Implements chronological data splitting, ground-truth evaluation, metric calculation
(Precision@K, Recall@K, F1@K, HitRate@K), coverage metrics (User, Catalog, Rule Coverage),
basket-size breakdown, antecedent rule-length breakdown, validation threshold sensitivity search,
and computational latency profiling.
"""

import time
import logging
from pathlib import Path
from typing import List, Dict, Set, Any, Tuple, Optional

import pandas as pd
import numpy as np

from src.recommendation.baseline_popularity import PopularityRecommender
from src.recommendation.baseline_mba import MBARecommender
from src.recommendation.recommendation_utils import Recommendation

logger = logging.getLogger(__name__)


def split_data_chronologically(
    df_clean: pd.DataFrame,
    val_start_date: str = "2011-10-01",
    test_start_date: str = "2011-11-01"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits dataset chronologically into Train, Validation, and Test sets.
    
    Args:
        df_clean (pd.DataFrame): Cleaned transaction DataFrame.
        val_start_date (str): Cutoff date for validation set start (YYYY-MM-DD).
        test_start_date (str): Cutoff date for test set start (YYYY-MM-DD).
        
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (train_df, val_df, test_df)
    """
    ts_val = pd.Timestamp(val_start_date)
    ts_test = pd.Timestamp(test_start_date)
    
    train_df = df_clean[df_clean['InvoiceDate'] < ts_val].copy()
    val_df = df_clean[(df_clean['InvoiceDate'] >= ts_val) & (df_clean['InvoiceDate'] < ts_test)].copy()
    test_df = df_clean[df_clean['InvoiceDate'] >= ts_test].copy()
    
    logger.info(f"Chronological Split: Train={len(train_df):,} rows, Val={len(val_df):,} rows, Test={len(test_df):,} rows")
    return train_df, val_df, test_df


def build_evaluation_test_cases(
    eval_df: pd.DataFrame,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Constructs evaluation test cases from a held-out dataset.
    For baskets with size >= 2, holds out 1 product as ground truth, and uses remaining as input.
    For baskets with size == 1, input basket is empty, ground truth is the item.
    
    Args:
        eval_df (pd.DataFrame): Validation or Test transactions DataFrame.
        seed (int): Random seed for reproducible holdout selection.
        
    Returns:
        List[Dict[str, Any]]: List of test case dictionaries containing:
            - 'invoice_no': str
            - 'customer_id': Optional[int]
            - 'input_basket': Set[str]
            - 'ground_truth': Set[str]
            - 'original_basket_size': int
    """
    rng = np.random.RandomState(seed)
    grouped = eval_df.groupby('InvoiceNo', sort=True)
    test_cases = []
    
    for inv_no, group in grouped:
        products = list(set(group['StockCode'].astype(str)))
        size = len(products)
        if size == 0:
            continue
            
        cust_id = group['CustomerID'].iloc[0] if 'CustomerID' in group.columns else None
        
        if size == 1:
            input_basket = set()
            ground_truth = set(products)
        else:
            # Deterministically select target item based on product code hash/seed
            target_idx = rng.randint(0, size)
            target_item = products[target_idx]
            input_basket = set(p for i, p in enumerate(products) if i != target_idx)
            ground_truth = {target_item}
            
        test_cases.append({
            'invoice_no': str(inv_no),
            'customer_id': cust_id,
            'input_basket': input_basket,
            'ground_truth': ground_truth,
            'original_basket_size': size
        })
        
    return test_cases


def calculate_metrics(
    recommendations: List[str],
    ground_truth: Set[str],
    k_list: List[int] = [3, 5, 10]
) -> Dict[str, float]:
    """
    Calculates Precision@K, Recall@K, F1@K, and HitRate@K for a single test case.
    
    Args:
        recommendations (List[str]): Ranked list of recommended product StockCodes.
        ground_truth (Set[str]): Ground truth StockCodes set.
        k_list (List[int]): Cutoff values K.
        
    Returns:
        Dict[str, float]: Calculated metrics dictionary.
    """
    metrics = {}
    gt_set = set(str(x) for x in ground_truth)
    gt_len = len(gt_set)
    
    for k in k_list:
        rec_k = [str(x) for x in recommendations[:k]]
        hits = len(set(rec_k).intersection(gt_set))
        
        prec = hits / k if k > 0 else 0.0
        rec = hits / gt_len if gt_len > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        hit_rate = 1.0 if hits > 0 else 0.0
        
        metrics[f'precision@{k}'] = float(prec)
        metrics[f'recall@{k}'] = float(rec)
        metrics[f'f1@{k}'] = float(f1)
        metrics[f'hitrate@{k}'] = float(hit_rate)
        
    return metrics


class Evaluator:
    """
    Runs evaluation suite across baseline recommendation models.
    """

    def __init__(self, eligible_products: Set[str]):
        """
        Args:
            eligible_products (Set[str]): Total catalog of eligible products.
        """
        self.eligible_products = set(str(x) for x in eligible_products)
        self.total_catalog_size = max(len(self.eligible_products), 1)

    def evaluate_model(
        self,
        recommender: Any,
        test_cases: List[Dict[str, Any]],
        model_name: str = "Model",
        ranking_strategy: Optional[str] = None,
        top_k: int = 10,
        custom_supp: Optional[float] = None,
        custom_conf: Optional[float] = None,
        custom_lift: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Evaluates a recommender model across test cases.
        
        Returns:
            Dict[str, Any]: Overall metric dictionary and per-case logs.
        """
        all_metrics = []
        recommended_products_all = set()
        user_covered_count = 0
        rule_covered_count = 0
        latencies_ms = []

        for case in test_cases:
            basket = case['input_basket']
            gt = case['ground_truth']

            t0 = time.perf_counter()
            if isinstance(recommender, PopularityRecommender):
                rec_objs = recommender.recommend(current_basket=basket, top_k=top_k)
                res = {'rule_matched': False, 'recommendations': rec_objs}
            elif isinstance(recommender, MBARecommender):
                res = recommender.recommend(
                    current_basket=basket,
                    ranking_strategy=ranking_strategy or "confidence",
                    top_k=top_k,
                    custom_support=custom_supp,
                    custom_confidence=custom_conf,
                    custom_lift=custom_lift
                )
                rec_objs = res['recommendations']
            elif hasattr(recommender, 'recommend') and 'customer_id' in case:
                res = recommender.recommend(
                    current_basket=basket,
                    customer_id=case.get('customer_id'),
                    top_k=top_k
                )
                rec_objs = res['recommendations']
            else:
                rec_objs = recommender(basket, top_k)
                res = {'rule_matched': False, 'recommendations': rec_objs}

            t_lat = (time.perf_counter() - t0) * 1000.0  # ms
            latencies_ms.append(t_lat)

            rec_ids = [r.product_id for r in rec_objs]
            
            if len(rec_ids) > 0:
                user_covered_count += 1
                recommended_products_all.update(rec_ids)

            if res.get('rule_matched', False):
                rule_covered_count += 1

            case_metrics = calculate_metrics(rec_ids, gt, k_list=[3, 5, 10])
            case_metrics['basket_size'] = case['original_basket_size']
            case_metrics['antecedent_len'] = len(basket)
            all_metrics.append(case_metrics)

        df_m = pd.DataFrame(all_metrics)
        n_cases = max(len(test_cases), 1)

        avg_metrics = df_m.mean().to_dict()
        avg_metrics['model_name'] = model_name
        avg_metrics['test_cases_count'] = len(test_cases)
        avg_metrics['user_coverage_pct'] = float((user_covered_count / n_cases) * 100.0)
        avg_metrics['catalog_coverage_pct'] = float((len(recommended_products_all) / self.total_catalog_size) * 100.0)
        avg_metrics['rule_coverage_pct'] = float((rule_covered_count / n_cases) * 100.0)
        avg_metrics['avg_latency_ms'] = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        avg_metrics['max_latency_ms'] = float(np.max(latencies_ms)) if latencies_ms else 0.0

        return {
            'summary': avg_metrics,
            'per_case_df': df_m
        }

    def evaluate_by_basket_size(
        self,
        recommender: Any,
        test_cases: List[Dict[str, Any]],
        model_name: str = "Model",
        ranking_strategy: str = "confidence",
        top_k: int = 5
    ) -> pd.DataFrame:
        """Evaluates model performance grouped by basket size ranges."""
        res = self.evaluate_model(
            recommender=recommender,
            test_cases=test_cases,
            model_name=model_name,
            ranking_strategy=ranking_strategy,
            top_k=top_k
        )
        df_p = res['per_case_df']

        bins = [0, 1, 5, 10, 1000]
        labels = ["Basket Size = 1", "Basket Size = 2–5", "Basket Size = 6–10", "Basket Size > 10"]
        df_p['basket_group'] = pd.cut(df_p['basket_size'], bins=bins, labels=labels)

        group_res = []
        for grp_name, group in df_p.groupby('basket_group', observed=False):
            if len(group) == 0:
                continue
            group_res.append({
                'model_name': model_name,
                'basket_group': str(grp_name),
                'test_cases_count': len(group),
                'precision@5': round(float(group['precision@5'].mean()), 4),
                'recall@5': round(float(group['recall@5'].mean()), 4),
                'f1@5': round(float(group['f1@5'].mean()), 4),
                'hitrate@5': round(float(group['hitrate@5'].mean()), 4)
            })

        return pd.DataFrame(group_res)

    def evaluate_by_rule_length(
        self,
        recommender: Any,
        test_cases: List[Dict[str, Any]],
        model_name: str = "Model",
        ranking_strategy: str = "confidence",
        top_k: int = 5
    ) -> pd.DataFrame:
        """Evaluates recommendation performance grouped by antecedent rule length."""
        res = self.evaluate_model(
            recommender=recommender,
            test_cases=test_cases,
            model_name=model_name,
            ranking_strategy=ranking_strategy,
            top_k=top_k
        )
        df_p = res['per_case_df']

        bins = [-1, 1, 2, 1000]
        labels = ["1-item Antecedent", "2-item Antecedent", "3+ item Antecedent"]
        df_p['rule_length_group'] = pd.cut(df_p['antecedent_len'], bins=bins, labels=labels)

        group_res = []
        for grp_name, group in df_p.groupby('rule_length_group', observed=False):
            if len(group) == 0:
                continue
            group_res.append({
                'model_name': model_name,
                'rule_length_group': str(grp_name),
                'test_cases_count': len(group),
                'precision@5': round(float(group['precision@5'].mean()), 4),
                'recall@5': round(float(group['recall@5'].mean()), 4),
                'f1@5': round(float(group['f1@5'].mean()), 4),
                'hitrate@5': round(float(group['hitrate@5'].mean()), 4)
            })

        return pd.DataFrame(group_res)
