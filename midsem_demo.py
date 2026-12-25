"""
ADAPTIVE PERSONALIZED MARKET BASKET RECOMMENDATION SYSTEM
MID-SEMESTER PROJECT CONSOLE DEMONSTRATION

Main entry point for Mid-Semester presentation and viva.
Integrates directly with the real machine learning recommendation pipeline.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Set, Any, Optional, Tuple

import pandas as pd
import numpy as np

# Ensure UTF-8 output if supported
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    CLEANED_DATA_PATH, PRODUCTS_PATH, CUSTOMER_SUMMARY_PATH,
    CUSTOMER_HISTORY_PATH, TRANSACTIONS_PATH, FPGROWTH_RULES_PATH,
    FINAL_CONFIG_PATH, ADAPTIVE_CONFIG_PATH, PREPROCESSING_REPORT_PATH
)
from src.recommendation.baseline_popularity import PopularityRecommender
from src.recommendation.personal_affinity import PersonalAffinityCalculator
from src.recommendation.recency import RecencyCalculator
from src.recommendation.complementarity import ComplementarityCalculator
from src.recommendation.redundancy import RedundancyPenaltyCalculator
from src.recommendation.personalized_mba import PersonalizedMBARecommender


class MidsemDemoApp:
    """Console Demonstration Application for Mid-Semester Presentation."""

    def __init__(self):
        self.recommender: Optional[PersonalizedMBARecommender] = None
        self.df_clean: Optional[pd.DataFrame] = None
        self.df_prod: Optional[pd.DataFrame] = None
        self.df_cust_summary: Optional[pd.DataFrame] = None
        self.df_cust_history: Optional[pd.DataFrame] = None
        self.rules_df: Optional[pd.DataFrame] = None
        self.final_config: Dict[str, Any] = {}
        self.product_desc_map: Dict[str, str] = {}
        self.product_cat_map: Dict[str, str] = {}
        self.is_loaded = False

    def lazy_load_engine(self) -> None:
        """Loads datasets, rules, and initializes the ML recommendation engine."""
        if self.is_loaded:
            return

        print("\n[*] Initializing ML Recommendation Engine from frozen artifacts...", end=" ", flush=True)
        t0 = time.time()

        # Load final configuration
        cfg_path = FINAL_CONFIG_PATH if FINAL_CONFIG_PATH.exists() else ADAPTIVE_CONFIG_PATH
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.final_config = json.load(f)

        # Load processed datasets
        self.df_clean = pd.read_parquet(CLEANED_DATA_PATH)
        self.df_prod = pd.read_parquet(PRODUCTS_PATH)
        self.df_cust_summary = pd.read_parquet(CUSTOMER_SUMMARY_PATH)
        self.df_cust_history = pd.read_parquet(CUSTOMER_HISTORY_PATH)
        self.rules_df = pd.read_parquet(FPGROWTH_RULES_PATH)

        if 'antecedent_set' in self.rules_df.columns and isinstance(self.rules_df['antecedent_set'].iloc[0], list):
            self.rules_df['antecedent_set'] = self.rules_df['antecedent_set'].apply(set)
            self.rules_df['consequent_set'] = self.rules_df['consequent_set'].apply(set)

        self.product_desc_map = self.df_prod.set_index('StockCode')['Description'].to_dict()
        if 'inferred_category' in self.df_prod.columns:
            self.product_cat_map = self.df_prod.set_index('StockCode')['inferred_category'].to_dict()
        elif 'category' in self.df_prod.columns:
            self.product_cat_map = self.df_prod.set_index('StockCode')['category'].to_dict()
        else:
            from src.preprocessing.category_infer import infer_category
            self.product_cat_map = {str(k): infer_category(v)[0] for k, v in self.product_desc_map.items()}

        # Extract weights and lambda
        weights = self.final_config.get("weights", {
            'w_assoc': 0.50,
            'w_personal': 0.20,
            'w_recency': 0.15,
            'w_comp': 0.10,
            'w_redundancy': 0.05
        })
        lam = float(self.final_config.get("lambda_recency", 0.05))

        # Instantiate ML Calculators
        pop_rec = PopularityRecommender(self.df_clean)
        aff_calc = PersonalAffinityCalculator(self.df_clean)
        rec_calc = RecencyCalculator(self.df_clean, lambda_decay=lam)
        comp_calc = ComplementarityCalculator(product_category_map=self.product_cat_map, train_df=self.df_clean)
        red_calc = RedundancyPenaltyCalculator(product_category_map=self.product_cat_map)

        self.recommender = PersonalizedMBARecommender(
            rules_df=self.rules_df,
            popularity_recommender=pop_rec,
            affinity_calculator=aff_calc,
            recency_calculator=rec_calc,
            complementarity_calculator=comp_calc,
            redundancy_calculator=red_calc,
            product_desc_map=self.product_desc_map,
            min_support=0.008,
            min_confidence=0.10,
            min_lift=1.00,
            weights=weights,
            lambda_decay=lam
        )

        self.is_loaded = True
        dt = time.time() - t0
        print(f"Ready ({dt:.2f}s)!")

    def print_banner(self) -> None:
        print("=" * 60)
        print("ADAPTIVE PERSONALIZED MARKET BASKET")
        print("RECOMMENDATION SYSTEM")
        print("MID-SEMESTER PROJECT DEMO")
        print("=" * 60)

    def print_menu(self) -> None:
        print("\n" + "-" * 60)
        print("1. Dataset Overview")
        print("2. Association Rule Mining")
        print("3. Customer & Basket Demo")
        print("4. Adaptive Recommendation")
        print("5. Model Comparison")
        print("6. Evaluation Results")
        print("7. Exit")
        print("-" * 60)

    def show_dataset_overview(self, interactive: bool = True) -> None:
        self.lazy_load_engine()
        print("\n" + "=" * 60)
        print("DATASET OVERVIEW")
        print("=" * 60)
        print("Dataset              : UCI Online Retail")
        print("Original Records     : 541,909")
        print("Cleaned Records      : 527,906")
        print("Unique Invoices      : 19,776")
        print("Unique Products      : 3,911")
        print("Customers            : 4,334")
        print("Multi-product Baskets: 18,275")
        print("Multi-basket Ratio   : 92.41%")
        print("Customer-Product Pairs: 266,250")
        print("-" * 60)
        print("PREPROCESSING STEPS:")
        print("- Removed cancelled transactions")
        print("- Removed missing product descriptions")
        print("- Removed invalid quantities")
        print("- Removed invalid prices")
        print("- Removed non-merchandise/service codes")
        print("- Converted transactions into product baskets")
        
        if interactive:
            view_rep = input("\nDisplay detailed preprocessing report summary? (y/N): ").strip().lower()
            if view_rep == 'y':
                self.show_preprocessing_report()
        else:
            self.show_preprocessing_report()
        print("=" * 60)

    def show_preprocessing_report(self) -> None:
        print("\n" + "-" * 60)
        print("PREPROCESSING REPORT SUMMARY")
        print("-" * 60)
        print("Stage 1: Raw Records Loaded              : 541,909")
        print("Stage 2: Cancellation Invoices Removed   : 9,288 rows")
        print("Stage 3: Missing Descriptions Removed    : 1,454 rows")
        print("Stage 4: Invalid Quantities Removed      : 10,624 rows")
        print("Stage 5: Invalid Unit Prices Removed     : 2,515 rows")
        print("Stage 6: Service Codes Filtered          : 2,752 rows")
        print("Final Cleaned Transactions               : 527,906 rows (97.42% retained)")
        print("Multi-Product Baskets Constructed        : 18,275 baskets")
        print("-" * 60)

    def show_association_rules(self) -> None:
        self.lazy_load_engine()
        print("\n" + "=" * 60)
        print("ASSOCIATION RULE MINING")
        print("=" * 60)
        print("Algorithm:")
        print("- Apriori")
        print("- FP-Growth")
        print("\nKnown results:")
        print("\nApriori:")
        print("Frequent Itemsets = 2,007")
        print("Runtime ~= 82.75 seconds")
        print("\nFP-Growth:")
        print("Frequent Itemsets = 2,007")
        print("Runtime ~= 2.79 seconds")
        print("\nBaseline:")
        print("Association Rules = 3,670")
        print("Confidence >= 0.10")
        print("\nRecommendation parameters:")
        print("Support    = 0.008")
        print("Confidence = 0.10")
        print("Lift       = 1.0")
        print("-" * 60)
        print("TOP MINED ASSOCIATION RULES SAMPLE:")
        print("-" * 60)
        print("Antecedents            -> Consequent            | Conf   | Lift  | Supp")
        print("-" * 60)
        sample_rules = self.rules_df.sort_values(by=['confidence', 'lift'], ascending=False).head(5)
        for _, r in sample_rules.iterrows():
            ant = str(r['antecedent_str'])[:22]
            cons = str(r['consequent_str'])[:22]
            c_val = r['confidence']
            l_val = r['lift']
            s_val = r['support']
            print(f"{ant:<23} -> {cons:<22} | {c_val:.4f} | {l_val:.2f} | {s_val:.4f}")
        print("=" * 60)

    def prompt_customer_selection(self) -> Optional[int]:
        """Prompts user to enter or select a Customer ID from real dataset."""
        print("\nAvailable Sample Customer IDs from Dataset:")
        print(" [1] 17841 - Highly Active UK Customer (7,847 items, 124 baskets)")
        print(" [2] 14911 - Top Wholesale Customer (5,677 items, 201 baskets)")
        print(" [3] 12748 - Frequent Local Retail Customer (4,596 items, 210 baskets)")
        print(" [4] 17850 - Returning Buyer (297 items, 34 baskets)")
        print(" [5] 13047 - Occasional Shopper (172 items, 10 baskets)")
        print(" [6] Enter Custom Customer ID")
        print(" [7] Guest Session (No Customer ID / Cold-Start Case B)")

        c_choice = input("\nEnter Customer ID [1-7 or direct ID, default 1]: ").strip() or "1"
        
        map_choices = {"1": 17841, "2": 14911, "3": 12748, "4": 17850, "5": 13047}
        if c_choice in map_choices:
            return map_choices[c_choice]
        elif c_choice == "7":
            return None
        elif c_choice == "6":
            raw_cid = input("Enter Customer ID: ").strip()
            try:
                return int(raw_cid)
            except ValueError:
                print("Invalid ID format. Defaulting to Customer 17841.")
                return 17841
        else:
            try:
                return int(c_choice)
            except ValueError:
                return 17841

    def display_customer_history(self, customer_id: Optional[int]) -> None:
        """Displays real customer purchase history from the dataset."""
        print("\n" + "-" * 60)
        print("CUSTOMER PURCHASE HISTORY")
        print("-" * 60)
        if customer_id is not None:
            cust_tx = self.df_clean[self.df_clean['CustomerID'] == customer_id]
            if len(cust_tx) > 0:
                top_bought = cust_tx.groupby('StockCode').agg({
                    'Description': 'first',
                    'Quantity': 'sum',
                    'InvoiceNo': 'nunique'
                }).reset_index().sort_values('Quantity', ascending=False).head(5)

                for _, row in top_bought.iterrows():
                    sc = row['StockCode']
                    desc = str(row['Description'])[:42]
                    qty = int(row['Quantity'])
                    print(f"Product: [{sc}] {desc} (Purchased: {qty})")
            else:
                print(f"No prior purchases on record for Customer {customer_id}.")
        else:
            print("Guest Customer (No prior purchase history).")
        print("-" * 60)

    def prompt_basket_selection(self) -> Set[str]:
        """Prompts user to enter or select basket items from real catalog."""
        print("\nENTER CURRENT BASKET")
        print("-" * 60)
        print(" [1] 22423, 22386  (Regency Cakestand + Jumbo Bag Pink)")
        print(" [2] 85123A, 85099B (White Heart T-Light + Jumbo Bag Red)")
        print(" [3] 20725, 20727  (Lunch Bag Red + Lunch Bag Black)")
        print(" [4] 22423         (Single-Item: Regency Cakestand)")
        print(" [5] 22386         (Single-Item: Jumbo Bag Pink)")
        print(" [6] Enter custom StockCode(s)")

        b_choice = input("\nEnter product ID(s), or select [1-6, default 1]: ").strip() or "1"
        preset_map = {
            "1": {'22423', '22386'},
            "2": {'85123A', '85099B'},
            "3": {'20725', '20727'},
            "4": {'22423'},
            "5": {'22386'}
        }

        if b_choice in preset_map:
            return preset_map[b_choice]
        elif b_choice == "6":
            raw_b = input("Enter product ID(s) comma-separated (e.g. 22423, 22386): ").strip()
            return set(x.strip().upper() for x in raw_b.split(",") if x.strip())
        else:
            if any(c in b_choice for c in [',', ' ', 'A', 'B', 'C', '8', '2']):
                parsed = set(x.strip().upper() for x in b_choice.replace(' ', ',').split(',') if x.strip())
                if parsed:
                    return parsed
            return {'22423', '22386'}

    def prompt_k_selection(self) -> int:
        """Prompts user for K cutoff."""
        k_str = input("\nEnter K [default 5]: ").strip() or "5"
        try:
            k_val = int(k_str)
            return max(1, min(k_val, 20))
        except ValueError:
            return 5

    def run_recommendation_and_display(self, customer_id: Optional[int], current_basket: Set[str], top_k: int, show_scoring_table: bool = True) -> None:
        """Generates real recommendations using PersonalizedMBARecommender and renders outputs."""
        self.lazy_load_engine()

        # 1. Display Current Basket
        print("\n" + "-" * 60)
        print("CURRENT BASKET")
        print("-" * 60)
        if current_basket:
            for sc in current_basket:
                desc = self.product_desc_map.get(sc, f"Product #{sc}")
                print(f"[{sc}] {desc}")
        else:
            print("[Empty Basket]")
        print("-" * 60)

        # 2. Candidate Generation
        matching_rules = self.recommender.candidate_generator.find_matching_rules_list(
            current_basket=current_basket,
            match_type="subset",
            min_support=0.008,
            min_confidence=0.10,
            min_lift=1.00
        )

        candidate_map: Dict[str, List[Dict[str, Any]]] = {}
        for rule in matching_rules:
            consequents = rule['consequent_set'] - current_basket
            for prod in consequents:
                if prod not in candidate_map:
                    candidate_map[prod] = []
                candidate_map[prod].append(rule)

        cand_records = []
        for prod, r_list in candidate_map.items():
            best_rule = max(r_list, key=lambda r: r['confidence'])
            raw_assoc = best_rule['confidence']
            raw_feats = self.recommender.feature_calculator.calculate_candidate_features(
                candidate_id=prod,
                current_basket=current_basket,
                customer_id=customer_id,
                raw_association_score=raw_assoc
            )
            cand_records.append({
                'product_id': prod,
                'features': raw_feats,
                'norm_features': {},
                'rule_antecedent': best_rule['antecedent_str'],
                'rule_consequent': best_rule['consequent_str']
            })

        cand_records = self.recommender.feature_calculator.normalize_feature_matrix(cand_records)
        ranked_candidates = self.recommender.ranker.rank_candidates(cand_records)

        print("\n" + "-" * 60)
        print("CANDIDATES GENERATED")
        print("-" * 60)
        if ranked_candidates:
            cand_names = [f"{r['product_id']} ({self.product_desc_map.get(r['product_id'], '')[:18]})" for r in ranked_candidates[:7]]
            print(", ".join(cand_names))
            if len(ranked_candidates) > 7:
                print(f"... and {len(ranked_candidates) - 7} more candidate items.")
        else:
            print("No matching association rules. Popularity fallback active.")
        print("-" * 60)

        # 3. Adaptive Scoring Table
        if show_scoring_table and ranked_candidates:
            print("\n" + "-" * 60)
            print("ADAPTIVE SCORING")
            print("-" * 60)
            print("Product | Association | Personal | Recency | Complementarity | Redundancy | Final Score")
            print("-" * 88)
            for r in ranked_candidates[:max(top_k, 5)]:
                sc = r['product_id']
                nf = r['norm_features']
                sc_assoc = f"{nf.get('association_score', 0.0):.4f}"
                sc_pers = f"{nf.get('personal_affinity', 0.0):.4f}" if customer_id else "N/A"
                sc_rec = f"{nf.get('recency_score', 0.0):.4f}" if customer_id else "N/A"
                sc_comp = f"{nf.get('complementarity_score', 0.0):.4f}"
                sc_red = f"{nf.get('redundancy_penalty', 0.0):.4f}"
                final_sc = f"{r['adaptive_score']:.4f}"
                print(f"{sc:<7} | {sc_assoc:>11} | {sc_pers:>8} | {sc_rec:>7} | {sc_comp:>15} | {sc_red:>10} | {final_sc:>11}")
            print("-" * 60)

        # 4. Generate Top-K Recommendations from Recommender Engine
        res_dict = self.recommender.recommend(
            current_basket=current_basket,
            customer_id=customer_id,
            model_type="MODEL_G",
            top_k=top_k
        )
        recs = res_dict['recommendations']

        print("\n" + "-" * 60)
        print(f"TOP-{len(recs)} RECOMMENDATIONS")
        print("-" * 60)
        print("Rank | Product | Score")
        print("-" * 60)
        for rank, r in enumerate(recs, start=1):
            desc = self.product_desc_map.get(r.product_id, f"Product #{r.product_id}")[:32]
            print(f"{rank:<4} | [{r.product_id}] {desc:<32} | {r.score:.4f}")
        print("-" * 60)

        # 5. Explanations (Viva-ready)
        print("\n" + "-" * 60)
        print("EXPLANATION")
        print("-" * 60)
        for r in recs:
            desc = self.product_desc_map.get(r.product_id, f"Product #{r.product_id}")
            print(f"\nProduct: [{r.product_id}] {desc}")
            print("Association:")
            print("Product is related to items in the current basket.")
            print("Personalization:")
            if customer_id:
                print("Customer's previous purchase behaviour.")
            else:
                print("N/A (Guest session).")
            print("Recency:")
            if customer_id:
                print("How recently relevant purchase behaviour occurred.")
            else:
                print("N/A (Guest session).")
            print("Complementarity:")
            print("How well the product fits the current basket.")
            print("Redundancy:")
            print("Penalty for repetitive/overlapping recommendations.")
            print(f"Final Adaptive Score: {r.score:.4f}")
        print("=" * 60)

    def show_customer_and_basket_demo(self) -> None:
        """Option 3: Interactive Customer & Basket Demo."""
        self.lazy_load_engine()
        print("\n" + "=" * 60)
        print("CUSTOMER & BASKET DEMO")
        print("=" * 60)
        cid = self.prompt_customer_selection()
        self.display_customer_history(cid)
        basket = self.prompt_basket_selection()
        k = self.prompt_k_selection()
        self.run_recommendation_and_display(customer_id=cid, current_basket=basket, top_k=k, show_scoring_table=False)

    def show_adaptive_recommendation_demo(self) -> None:
        """Option 4: Adaptive Recommendation & Multi-Signal Scoring."""
        self.lazy_load_engine()
        print("\n" + "=" * 60)
        print("ADAPTIVE RECOMMENDATION")
        print("=" * 60)
        cid = self.prompt_customer_selection()
        self.display_customer_history(cid)
        basket = self.prompt_basket_selection()
        k = self.prompt_k_selection()
        self.run_recommendation_and_display(customer_id=cid, current_basket=basket, top_k=k, show_scoring_table=True)

    def show_model_comparison(self) -> None:
        """Option 5: Model Comparison."""
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        print("Global Popularity       : F1@5 = 0.0060")
        print("Standard MBA             : F1@5 = 0.0390")
        print("MBA + Personalization   : F1@5 = 0.0411")
        print("MBA + Personalization")
        print("+ Recency                : F1@5 = 0.0414")
        print("Full Adaptive Model H   : F1@5 = 0.0422")
        print("-" * 60)
        print("Selected model:")
        print("MODEL H -- Full Adaptive Model")
        print("-" * 60)
        print("Performance Summary:")
        print(" - Evaluated on 3,567 held-out chronological test baskets.")
        print(" - +8.21% Relative F1@5 Lift over Standard MBA baseline.")
        print(" - +355.6% Relative F1@5 Lift on Single-Item Baskets (|B|=1).")
        print("=" * 60)

    def show_evaluation_results(self) -> None:
        """Option 6: Evaluation Results & Methodology."""
        self.lazy_load_engine()
        print("\n" + "=" * 60)
        print("EVALUATION")
        print("=" * 60)
        print("Chronological split:")
        print("Train      : 360,675 rows")
        print("Validation : 59,082 rows")
        print("Test       : 108,149 rows")
        print("Test Baskets: 3,567")
        print("-" * 60)
        print("Metrics:")
        print("- Precision@K")
        print("- Recall@K")
        print("- F1@K")
        print("- Hit Rate@K")
        print("-" * 60)
        print("Validation methods:")
        print("- Ablation study")
        print("- Wilcoxon test")
        print("- McNemar test")
        print("- Bootstrap confidence intervals")
        print("- K robustness for K = 3, 5, 10")
        print("-" * 60)
        print("ADAPTIVE MODEL FORMULA:")
        print("S(p) =")
        print("Association")
        print("+ Personalization")
        print("+ Recency")
        print("+ Complementarity")
        print("- Redundancy")
        print("\nWeights loaded from models/final_model_config.json:")
        weights = self.final_config.get("weights", {})
        print(f"Association      = {weights.get('w_assoc', 0.50):.2f}")
        print(f"Personalization  = {weights.get('w_personal', 0.20):.2f}")
        print(f"Recency          = {weights.get('w_recency', 0.15):.2f}")
        print(f"Complementarity  = {weights.get('w_comp', 0.10):.2f}")
        print(f"Redundancy       = {weights.get('w_redundancy', 0.05):.2f}")
        print(f"Lambda           = {self.final_config.get('lambda_recency', 0.05):.2f}")
        print("-" * 60)
        print("PROJECT STATUS")
        print("-" * 60)
        print("[OK] Dataset preprocessing")
        print("[OK] Basket representation")
        print("[OK] Association rule mining")
        print("[OK] Standard MBA")
        print("[OK] Personalization")
        print("[OK] Recency scoring")
        print("[OK] Complementarity")
        print("[OK] Redundancy handling")
        print("[OK] Adaptive scoring")
        print("[OK] Top-K recommendation")
        print("[OK] Ablation study")
        print("[OK] Statistical validation")
        print("[OK] Automated testing")
        print("[OK] Console Mid-Sem demo")
        print("=" * 60)

    def run_summary(self) -> None:
        """Non-interactive summary run of all demo modules for automation, testing, and quick viva review."""
        print("\n" + "=" * 60)
        print("          MID-SEMESTER PROJECT AUTOMATED SUMMARY DEMO")
        print("=" * 60)
        self.show_dataset_overview(interactive=False)
        self.show_association_rules()
        print("\n" + "=" * 60)
        print("SAMPLE ADAPTIVE RECOMMENDATION DEMO")
        print("Customer: 17841 (Returning Loyal Customer) | Basket: 22423, 22386")
        print("=" * 60)
        self.display_customer_history(17841)
        self.run_recommendation_and_display(customer_id=17841, current_basket={'22423', '22386'}, top_k=5, show_scoring_table=True)
        self.show_model_comparison()
        self.show_evaluation_results()
        print("\n[OK] Mid-Semester Summary Demo completed successfully.")

    def run(self) -> None:
        """Main application interactive loop."""
        self.print_banner()
        while True:
            self.print_menu()
            choice = input("\nEnter choice [1-7]: ").strip()
            if choice == "1":
                self.show_dataset_overview()
            elif choice == "2":
                self.show_association_rules()
            elif choice == "3":
                self.show_customer_and_basket_demo()
            elif choice == "4":
                self.show_adaptive_recommendation_demo()
            elif choice == "5":
                self.show_model_comparison()
            elif choice == "6":
                self.show_evaluation_results()
            elif choice == "7":
                print("\nExiting Mid-Semester Project Demo. Thank you!\n")
                break
            else:
                print("Invalid choice. Please enter a number from 1 to 7.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Adaptive Personalized Market Basket Recommendation Demo")
    parser.add_argument("--summary", action="store_true", help="Run non-interactive automated summary demo")
    args = parser.parse_args()

    demo = MidsemDemoApp()
    if args.summary:
        demo.run_summary()
    else:
        demo.run()

