# Association Rule Mining Report (Phase 5)

**Project Title:** Adaptive Personalized Market Basket Recommendation System  
**Dataset:** UCI Online Retail Cleaned Transactions  
**Mining Algorithms Evaluated:** Apriori & FP-Growth  
**Generated Date:** 2026-08-15  

---

## 1. Executive Summary & Benchmark Metrics

| Metric | Apriori Benchmark | FP-Growth Benchmark | Performance Ratio / Comparison |
| :--- | :--- | :--- | :--- |
| **Baseline Minimum Support** | 0.01 (1% = 197 Invoices) | 0.01 (1% = 197 Invoices) | Identical support threshold |
| **Baseline Minimum Confidence** | 0.10 (10%) | 0.10 (10%) | Identical confidence filter |
| **Discovered Frequent Itemsets** | 2,007 | 2,007 | **Identical itemset count** (Verification pass) |
| **Generated Association Rules** | 3,670 | 3,670 | **Identical rule count** (Verification pass) |
| **Mining Execution Runtime** | **82.75 seconds** | **2.79 seconds** | **FP-Growth is 29.66x faster** than Apriori |
| **Product Catalog Coverage** | 255 products (6.52%) | 255 products (6.52%) | Active merchandise catalog coverage |
| **Transaction Invoice Coverage** | 17,108 invoices (86.51%) | 17,108 invoices (86.51%) | High transaction antecedent match rate |

---

## 2. Computational Runtime Comparison: Apriori vs FP-Growth

- **Apriori Runtime:** **82.75s** (Requires multiple database scan passes for candidate generation $C_k$).
- **FP-Growth Runtime:** **2.79s** (Builds a compact FP-tree structure in 2 passes, avoiding candidate generation overhead).
- **Speedup Factor:** FP-Growth executed **29.66x faster** on this dataset.

![Apriori vs FP-Growth Runtime](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig12_apriori_vs_fpgrowth_runtime.png)

---

## 3. Threshold Analysis & Grid Experiments

Systematic grid search across Support in [0.008, 0.01, 0.015, 0.02, 0.03, 0.05] and Confidence in [0.1, 0.2, 0.3, 0.4, 0.5] produced the following relationship:

![Threshold vs Rules Yield](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig11_threshold_vs_rules.png)
![Support vs Coverage](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig13_support_vs_coverage.png)

### Recommended Baseline Configuration for Recommendation Engine:
- **Selected Minimum Support:** `0.01` (1% = 197 invoices)
- **Selected Minimum Confidence:** `0.10` (10%)
- **Selected Minimum Lift:** `1.20`
- **Rationale:** At `min_support=0.01` and `min_confidence=0.10`, the system generates **3,670 high-quality association rules** covering **86.51%** of transactions while eliminating noisy rare pairs.

---

## 4. Top Association Rules Evaluation

### A. Top 10 Rules Ranked by Support (Most Frequent Co-occurrences)
| Antecedent (Item A) | Consequent (Item B) | Support | Confidence | Lift |
| :--- | :--- | :--- | :--- | :--- |
| JUMBO BAG RED RETROSPOT | JUMBO BAG PINK POLKADOT | 0.0417 | 0.3949 | 6.41 |
| JUMBO BAG PINK POLKADOT | JUMBO BAG RED RETROSPOT | 0.0417 | 0.6773 | 6.41 |
| GREEN REGENCY TEACUP AND SAUCER | ROSES REGENCY TEACUP AND SAUCER | 0.0388 | 0.7572 | 14.06 |
| ROSES REGENCY TEACUP AND SAUCER | GREEN REGENCY TEACUP AND SAUCER | 0.0388 | 0.7202 | 14.06 |
| JUMBO BAG RED RETROSPOT | JUMBO STORAGE BAG SUKI | 0.0366 | 0.3466 | 5.79 |
| JUMBO STORAGE BAG SUKI | JUMBO BAG RED RETROSPOT | 0.0366 | 0.6115 | 5.79 |
| JUMBO SHOPPER VINTAGE RED PAISLEY | JUMBO BAG RED RETROSPOT | 0.0344 | 0.5787 | 5.48 |
| JUMBO BAG RED RETROSPOT | JUMBO SHOPPER VINTAGE RED PAISLEY | 0.0344 | 0.3255 | 5.48 |
| LUNCH BAG RED RETROSPOT | LUNCH BAG SUKI DESIGN | 0.0331 | 0.4185 | 6.45 |
| LUNCH BAG SUKI DESIGN | LUNCH BAG RED RETROSPOT | 0.0331 | 0.5101 | 6.45 |


### B. Top 10 Rules Ranked by Confidence (Highest Conditional Probability)
| Antecedent (Item A) | Consequent (Item B) | Support | Confidence | Lift |
| :--- | :--- | :--- | :--- | :--- |
| HERB MARKER THYME, HERB MARKER PARSLEY | HERB MARKER ROSEMARY | 0.0103 | 0.9531 | 78.53 |
| HERB MARKER THYME, HERB MARKER BASIL | HERB MARKER ROSEMARY | 0.0101 | 0.9524 | 78.48 |
| REGENCY TEA PLATE ROSES, REGENCY TEA PLATE PINK | REGENCY TEA PLATE GREEN | 0.0129 | 0.9480 | 49.20 |
| HERB MARKER ROSEMARY, HERB MARKER PARSLEY | HERB MARKER THYME | 0.0103 | 0.9442 | 78.79 |
| HERB MARKER ROSEMARY, HERB MARKER BASIL | HERB MARKER THYME | 0.0101 | 0.9346 | 77.98 |
| HERB MARKER THYME | HERB MARKER ROSEMARY | 0.0112 | 0.9325 | 76.84 |
| WOODEN HEART CHRISTMAS SCANDINAVIAN, WOODEN TREE CHRISTMAS SCANDINAVIAN | WOODEN STAR CHRISTMAS SCANDINAVIAN | 0.0117 | 0.9277 | 35.83 |
| HERB MARKER ROSEMARY | HERB MARKER THYME | 0.0112 | 0.9208 | 76.84 |
| WOODLAND CHARLOTTE BAG, STRAWBERRY CHARLOTTE BAG, CHARLOTTE BAG PINK POLKADOT | RED RETROSPOT CHARLOTTE BAG | 0.0122 | 0.9202 | 17.63 |
| WOODLAND CHARLOTTE BAG, STRAWBERRY CHARLOTTE BAG, CHARLOTTE BAG SUKI DESIGN, CHARLOTTE BAG PINK POLKADOT | RED RETROSPOT CHARLOTTE BAG | 0.0103 | 0.9189 | 17.61 |


### C. Top 10 Rules Ranked by Lift (Strongest Association Strength)
| Antecedent (Item A) | Consequent (Item B) | Support | Confidence | Lift |
| :--- | :--- | :--- | :--- | :--- |
| HERB MARKER THYME | HERB MARKER ROSEMARY, HERB MARKER PARSLEY | 0.0103 | 0.8565 | 78.79 |
| HERB MARKER ROSEMARY, HERB MARKER PARSLEY | HERB MARKER THYME | 0.0103 | 0.9442 | 78.79 |
| HERB MARKER THYME, HERB MARKER PARSLEY | HERB MARKER ROSEMARY | 0.0103 | 0.9531 | 78.53 |
| HERB MARKER ROSEMARY | HERB MARKER THYME, HERB MARKER PARSLEY | 0.0103 | 0.8458 | 78.53 |
| HERB MARKER THYME, HERB MARKER BASIL | HERB MARKER ROSEMARY | 0.0101 | 0.9524 | 78.48 |
| HERB MARKER ROSEMARY | HERB MARKER THYME, HERB MARKER BASIL | 0.0101 | 0.8333 | 78.48 |
| HERB MARKER THYME | HERB MARKER ROSEMARY, HERB MARKER BASIL | 0.0101 | 0.8439 | 77.98 |
| HERB MARKER ROSEMARY, HERB MARKER BASIL | HERB MARKER THYME | 0.0101 | 0.9346 | 77.98 |
| HERB MARKER ROSEMARY | HERB MARKER THYME | 0.0112 | 0.9208 | 76.84 |
| HERB MARKER THYME | HERB MARKER ROSEMARY | 0.0112 | 0.9325 | 76.84 |


---

## 5. Methodological Analysis: Why Lift is Critical

> **Important Research Insight:** High confidence alone can be misleading for highly popular items. For example, if product B appears in 25% of all transactions globally, any item A will naturally have a confidence P(B|A) >= 0.25 by random chance.  
> **Lift Metric:** Lift(A => B) = P(A & B) / (P(A) * P(B)) measures how much more frequently A and B occur together than expected if they were independent. A Lift score > 1.0 confirms a genuine positive association.

---

## 6. Generated Artifacts & Model Persistences

1. `models/apriori_rules.parquet`: Serialized rules generated via Apriori.
2. `models/fpgrowth_rules.parquet`: Serialized rules generated via FP-Growth.
3. `reports/association_threshold_results.csv`: Grid search experiment results across 30 parameter combinations.
4. `notebooks/02_association_rule_mining.ipynb`: Executable Jupyter notebook reproducing the association mining workflow.
