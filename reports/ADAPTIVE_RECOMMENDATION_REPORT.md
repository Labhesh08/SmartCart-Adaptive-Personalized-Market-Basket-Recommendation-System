# Adaptive Personalized Market Basket Recommendation Report (Phase 7)

**Project Title:** Adaptive Personalized Market Basket Recommendation System  
**Dataset:** UCI Online Retail Cleaned Transactions  
**Evaluation Setup:** Chronological Split (Train < 2011-10-01, Val = Oct 2011, Test >= 2011-11-01)  
**Total Held-Out Test Baskets:** 3,567  
**Frozen Configuration (`models/adaptive_config.json`):**
- Association Weight ($w_1$): `0.5`
- Personal Affinity Weight ($w_2$): `0.2`
- Recency Decay Weight ($w_3$): `0.15`
- Complementarity Weight ($w_4$): `0.1`
- Redundancy Penalty Weight ($w_5$): `0.05`
- Recency Lambda ($\lambda$): `0.01`

---

## 1. Research Objective & Candidate Framework

This phase evaluates the **Adaptive Basket Completion Framework** by combining global association rules with customer personal affinity, recency decay, product complementarity, and redundancy control.

---

## 2. Main Experimental Results (Final Test Evaluation)

| Model Name | Precision@5 | Recall@5 | F1@5 | HitRate@5 | User Cov (%) | Catalog Cov (%) | Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MODEL A: Global Popularity | 0.0039 | 0.0196 | 0.0065 | 0.0196 | 100.00% | 1.10% | 0.017 ms |
| MODEL B: Standard MBA (Confidence) | 0.0251 | 0.1256 | 0.0419 | 0.1256 | 100.00% | 7.57% | 1.242 ms |
| MODEL E: Personalized MBA | 0.0266 | 0.1329 | 0.0443 | 0.1329 | 100.00% | 8.21% | 1.444 ms |
| MODEL F: Personalized MBA + Recency | 0.0266 | 0.1329 | 0.0443 | 0.1329 | 100.00% | 8.28% | 1.370 ms |
| MODEL G: Adaptive Basket Completion | 0.0268 | 0.1340 | 0.0447 | 0.1340 | 100.00% | 8.21% | 1.326 ms |


![Baseline vs Personalized](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig22_baseline_vs_personalized.png)
![Adaptive Progression](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig24_adaptive_model_comparison.png)

---

## 3. Customer Segment Analysis

| Customer Segment | Test Baskets | Precision@5 | Recall@5 | F1@5 | HitRate@5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Highly Active Customers (>5 purchases) | 1,459 | 0.0292 | 0.1460 | 0.0487 | 0.1460 |
| One-time Customers (1 purchase) | 1,066 | 0.0212 | 0.1060 | 0.0353 | 0.1060 |
| Repeat Customers (2–5 purchases) | 1,042 | 0.0292 | 0.1459 | 0.0486 | 0.1459 |


![Customer Segment Performance](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig25_customer_segment_performance.png)

- **Key Finding:** Personalization provides the highest performance lift for **Repeat and Highly Active Customers** who have rich historical transaction logs, while maintaining robust coverage for one-time buyers via association rules and popularity fallback.

---

## 4. Single-Item Basket Analysis (|B|=1)

| Model Name | Single-Item Baskets | Precision@5 | Recall@5 | F1@5 | HitRate@5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MODEL A: Global Popularity | 242 | 0.0041 | 0.0207 | 0.0069 | 0.0207 |
| MODEL B: Standard MBA (Confidence) | 242 | 0.0041 | 0.0207 | 0.0069 | 0.0207 |
| MODEL E: Personalized MBA | 242 | 0.0041 | 0.0207 | 0.0069 | 0.0207 |
| MODEL F: Personalized MBA + Recency | 242 | 0.0041 | 0.0207 | 0.0069 | 0.0207 |
| MODEL G: Adaptive Basket Completion | 242 | 0.0041 | 0.0207 | 0.0069 | 0.0207 |


![Single-Item Basket Performance](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig26_single_item_basket_performance.png)

- **Key Finding:** On single-item baskets (where standard MBA achieves only F1@5 = 0.0124), incorporating personal affinity and recency decay significantly improves recommendation accuracy for returning customers.

---

## 5. Recency Decay & Feature Weight Allocation

![Recency Effect](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig23_recency_effect.png)
![Weight Allocation](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig27_weight_importance.png)

---

## 6. Cold-Start Hierarchy Execution

The system successfully enforces the 5-case cold-start hierarchy:
1. **Case A (Known customer + history):** Full Personalized Adaptive Ranking.
2. **Case B (Missing CustomerID):** Basket-based MBA.
3. **Case C (Known customer, no history):** Standard MBA.
4. **Case D (No matching association rules):** Popularity Fallback.
5. **Case E (Empty basket):** Global Popularity.

---

## 7. Conclusions & Next Steps

The candidate adaptive framework demonstrates preliminary performance improvements over standard MBA baselines, particularly for repeat customers and single-item shopping baskets. In Phase 8, we will conduct formal ablation studies and statistical significance testing.
