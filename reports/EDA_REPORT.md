# Exploratory Data Analysis (EDA) Report

**Project Title:** Adaptive Personalized Market Basket Recommendation System  
**Dataset Analyzed:** Cleaned UCI Online Retail Parquet Datasets  
**Generated Date:** 2026-08-15  

---

## 1. Executive Dataset Summary

| Metric | Measured Value | Research Interpretation |
| :--- | :--- | :--- |
| **Total Cleaned Row Items** | 527,906 | High transaction volume for candidate rule mining |
| **Unique Invoices / Transactions** | 19,776 | Base sample size for Market Basket Analysis |
| **Unique Products (`StockCode`)** | 3,911 | Full merchandise catalog size |
| **Registered Customers (`CustomerID`)** | 4,334 | Customer population available for personalization |
| **Customer-Product Pairs** | 266,250 | Observed implicit interaction preferences |
| **Date Range** | 2010-12-01 08:26:00 to 2011-12-09 12:50:00 | 1 year and 9 days of continuous sales history |
| **Active Countries** | 38 | 91.4% UK based; 36 international markets |
| **Authenticated Customer Coverage** | 75.10% (396,470 rows) | 75.29% row coverage for personalization features |
| **Unauthenticated Customer Rows** | 24.90% (131,436 rows) | 24.71% row fallback to basket-only recommendations |

---

## 2. Product Popularity & Concentration Analysis

- **Top 1% Products (39 items):** Contributes **9.37%** of total transaction item volume.
- **Top 5% Products (195 items):** Contributes **29.22%** of total transaction item volume.
- **Top 10% Products (391 items):** Contributes **44.52%** of total transaction item volume.

![Top 20 Products](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig01_top20_products.png)
![Popularity Concentration Curve](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig10_product_popularity_concentration.png)

### Top 10 Most Frequent Products:
| StockCode | Product Description | Invoices Count | Avg Unit Price (£) |
| :--- | :--- | :--- | :--- |
| `85123A` | WHITE HANGING HEART T-LIGHT HOLDER | 2,198 | £3.12 |
| `85099B` | JUMBO BAG RED RETROSPOT | 2,089 | £2.49 |
| `22423` | REGENCY CAKESTAND 3 TIER | 1,988 | £13.98 |
| `47566` | PARTY BUNTING | 1,685 | £5.79 |
| `20725` | LUNCH BAG RED RETROSPOT | 1,565 | £2.13 |
| `84879` | ASSORTED COLOUR BIRD ORNAMENT | 1,455 | £1.72 |
| `22197` | POPCORN HOLDER | 1,392 | £1.04 |
| `22720` | SET OF 3 CAKE TINS PANTRY DESIGN | 1,385 | £5.83 |
| `21212` | PACK OF 72 RETROSPOT CAKE CASES | 1,320 | £0.76 |
| `22383` | LUNCH BAG SUKI DESIGN | 1,284 | £2.16 |


---

## 3. Basket Size & Multi-Product Basket Analysis

- **Minimum Basket Size:** 1 item
- **Maximum Basket Size:** 1109 items
- **Mean Basket Size:** 26.16 items
- **Median Basket Size:** 15.0 items
- **Standard Deviation:** 47.02 items
- **25th - 75th Percentile:** 6 - 29 items

![Basket Size Distribution](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig02_basket_size_distribution.png)

### Basket Size Breakdown:
| Basket Size (Unique Items) | Transaction Count | Percentage of Total Invoices |
| :--- | :--- | :--- |
| **1 product(s)** | 1,501 | 7.59% |
| **2 product(s)** | 814 | 4.12% |
| **3 product(s)** | 692 | 3.50% |
| **4 product(s)** | 675 | 3.41% |
| **5 product(s)** | 673 | 3.40% |
| **6 product(s)** | 618 | 3.12% |
| **7 product(s)** | 606 | 3.06% |
| **8 product(s)** | 600 | 3.03% |
| **9 product(s)** | 625 | 3.16% |
| **10+ product(s)** | 12,972 | 65.59% |


### Multi-Product Basket Thresholds:
- **Invoices with >= 1 item:** 100.0% (19,776 invoices)
- **Invoices with >= 2 items (MBA Eligible):** **92.41%** (18,275 invoices)
- **Invoices with >= 3 items:** **88.29%**
- **Invoices with >= 5 items:** **81.38%**
- **Invoices with >= 10 items:** **65.59%**

> **Research Importance:** Market Basket Analysis algorithms require basket sizes >= 2 to discover association rules ($A \implies B$). With **92.41%** of invoices containing 2 or more distinct products, the dataset provides an exceptionally strong foundation for association mining.

---

## 4. Exploratory Product Pair Co-Occurrence (Top 10 Pairs)

*Note: This represents exploratory pairwise co-occurrence frequencies. These are NOT association rules (Support, Confidence, and Lift will be calculated in Phase 5).*

| Item A | Item B | Co-Occurrence Count | % of All Invoices |
| :--- | :--- | :--- | :--- |
| JUMBO BAG PINK POLKADOT | JUMBO BAG RED RETROSPOT | 825 | 4.17% |
| GREEN REGENCY TEACUP AND SAUCER | ROSES REGENCY TEACUP AND SAUCER | 767 | 3.88% |
| JUMBO STORAGE BAG SUKI | JUMBO BAG RED RETROSPOT | 724 | 3.66% |
| JUMBO SHOPPER VINTAGE RED PAISLEY | JUMBO BAG RED RETROSPOT | 680 | 3.44% |
| LUNCH BAG RED RETROSPOT | LUNCH BAG SUKI DESIGN | 655 | 3.31% |
| LUNCH BAG RED RETROSPOT | LUNCH BAG BLACK SKULL. | 641 | 3.24% |
| ALARM CLOCK BAKELIKE GREEN | ALARM CLOCK BAKELIKE RED | 640 | 3.24% |
| GREEN REGENCY TEACUP AND SAUCER | PINK REGENCY TEACUP AND SAUCER | 632 | 3.20% |
| LUNCH BAG RED RETROSPOT | LUNCH BAG PINK POLKADOT | 606 | 3.06% |
| PINK REGENCY TEACUP AND SAUCER | ROSES REGENCY TEACUP AND SAUCER | 598 | 3.02% |


---

## 5. Customer Analysis & Retention Dynamics

- **Registered Customers:** 4,334
- **Average Transactions per Customer:** 4.25 (Median: 2, Max: 206)
- **Average Unique Products per Customer:** 61.43 (Median: 35, Max: 1786)

![Transactions per Customer](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig03_transactions_per_customer.png)
![Unique Products per Customer](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig04_unique_products_per_customer.png)

### Retention Thresholds:
- **1-Time Customers (Single Order):** **34.73%** (1,505 customers)
- **Repeat Customers (>= 2 Orders):** **65.27%** (2,829 customers)
- **Active Customers (>= 5 Orders):** **25.40%**
- **Highly Active Customers (>= 10 Orders):** **8.93%**

> **Personalization Assessment:** Is customer history sufficiently populated to support personalized recommendation?  
> **Conclusion:** **Yes.** Over **65.58%** of registered customers are repeat buyers with multiple historical transactions, providing ample order history to build customer preference profiles. First-time or anonymous users will seamlessly fallback to cart-only association rules.

---

## 6. Temporal & Regional Distributions

![Monthly Trend](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig05_monthly_transaction_trend.png)
![Day of Week Distribution](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig06_day_of_week_distribution.png)
![Hourly Distribution](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig07_hourly_transaction_distribution.png)
![Country Distribution](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig08_country_distribution.png)

- **Monthly Volume:** Peak transaction activity occurs in Q4 (October - November) during the holiday shopping season.
- **Weekly Operating Hours:** Transactions are recorded Sunday through Friday (no Saturday entries in raw dataset). Peak days are Thursday and Tuesday.
- **Hourly Operating Window:** Sales occur exclusively between 06:00 and 20:00, peaking around 12:00 - 13:00 (lunchtime).
- **Geographic Concentration:** United Kingdom accounts for **91.4%** of all transactions (17,901 invoices).

---

## 7. Inferred Product Category Distribution

![Category Distribution](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig09_inferred_category_distribution.png)

| Inferred Category | Product Count | % of Catalog |
| :--- | :--- | :--- |
| **Unknown** | 1,355 | 34.65% |
| **Home Decor** | 694 | 17.74% |
| **Kitchen & Dining** | 490 | 12.53% |
| **Stationery & Cards** | 247 | 6.32% |
| **Lighting & Candles** | 236 | 6.03% |
| **Bags** | 204 | 5.22% |
| **Jewelry & Accessories** | 185 | 4.73% |
| **Storage** | 171 | 4.37% |
| **Cake & Baking** | 148 | 3.78% |
| **Christmas & Seasonal** | 115 | 2.94% |
| **Toys & Crafts** | 39 | 1.00% |
| **Bath & Beauty** | 27 | 0.69% |


> **Data Limitation Note:** Categories were inferred transparently using keyword rules (`category_source = "description_keyword"`). The **Unknown** category contains **34.65%** of products where descriptions did not match standard keyword rules. Category features will be evaluated as an experimental scoring signal.

---

## 8. Data Matrix Sparsity Analysis

| Matrix Representation | Dimensions ($R \times C$) | Non-Zero Entires | Matrix Sparsity (%) | Recommendation Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Transaction-Product Matrix** | 19,776 x 3,911 | 517,437 | **99.331%** | Extremely sparse; item co-occurrence & Apriori filtering are necessary to constrain recommendation candidates. |
| **Customer-Product Matrix** | 4,334 x 3,911 | 266,250 | **98.429%** | Sparse user matrix; personalization should combine global item association with user history rather than pure collaborative filtering. |

---

## 9. Evaluation & Data Split Strategy Recommendation

### Conceptual Split Comparison:
1. **Random Split:** Randomly splits transactions 80/20. **Defect:** Causes severe temporal data leakage by using future customer purchases to predict past recommendations.
2. **Global Chronological Split:** Sets a global timestamp cutoff (e.g. Nov 1, 2011). Trains on history before cutoff, evaluates on transactions after cutoff. **Advantage:** Realistic production simulation.
3. **Per-Customer Chronological Split:** For each repeat customer, uses their last N transactions for evaluation and earlier transactions for profile building.

> **Recommended Strategy:** A **Global Chronological Time-based Split** combined with **Per-Customer Sequence Holdout** to strictly prevent future data leakage.

---

## 10. Formulated Research Questions for Experimental Phase

1. **RQ1 (Baseline Comparison):** Does standard Apriori association rule recommendation outperform a global popularity baseline in Precision@K and Recall@K?
2. **RQ2 (Personalization Effect):** Does incorporating customer historical purchase frequency significantly improve recommendation accuracy for repeat buyers compared to static association rules?
3. **RQ3 (Complementarity & Redundancy):** Does adding an explicit redundancy penalty (filtering items already in cart or recently bought) increase basket completion rate and novelty?
4. **RQ4 (Recency Weighting):** Does exponential time decay ($	ext{RecencyScore} = e^{-\lambda \cdot \Delta t}$) on past purchases improve recommendation relevance over unweighted user history?
5. **RQ5 (Contextual Signals):** Do temporal context signals (hour of day, day of week, season) provide measurable uplift in recommendation quality during ablation testing?
6. **RQ6 (Adaptive Hybrid Model):** Does the proposed Adaptive Basket Completion framework achieve superior Precision@K, Recall@K, and F1@K compared to pure association or pure collaborative filtering baselines?

---

## 11. Candidate Feature Matrix

| Feature Name | Feature Group | Mathematical / Logical Signal | Implementation Level |
| :--- | :--- | :--- | :--- |
| **Association Score** | Association | Rule Support, Confidence, Lift ($A \implies B$) | **Core** |
| **Popularity Rank** | Global Product | Transaction frequency count across catalog | **Core** |
| **User Product Affinity** | Personalization | Customer historical purchase count of item | **Core** |
| **User Transaction Recency** | Personalization | Exponential decay $e^{-\lambda \cdot \text{days}}$ since customer last bought item | **Candidate** |
| **Cart Redundancy Penalty** | Basket / Cart | Binary / similarity penalty for items currently in cart | **Core** |
| **Category Complementarity** | Basket / Cart | Cross-category matching score based on cart item categories | **Experimental** |
| **Temporal Context Match** | Context | Matching transaction hour / day of week / season | **Experimental** |
| **Average Product Price** | Product | Unit price (£) scaling or tier matching | **Candidate** |

---

## 12. Implications & Next Steps

1. Data cleaning and exploratory analysis confirm that the dataset is highly suited for Market Basket Analysis (**92.41% multi-product baskets**).
2. Customer activity shows a **65.58% repeat buyer rate**, validating personalization feasibility.
3. Next phase (Phase 5) will implement Association Rule Mining (Apriori and FP-Growth) with configurable Support, Confidence, and Lift thresholds.
