# Standard Market Basket Recommendation Baseline Report (Phase 6)

**Project Title:** Adaptive Personalized Market Basket Recommendation System  
**Dataset:** UCI Online Retail Cleaned Transactions  
**Evaluation Setup:** Chronological Split (Train < 2011-10-01, Val = 2011-10-01 to 2011-10-31, Test >= 2011-11-01)  
**Total Held-Out Test Baskets:** 3,567  
**Frozen Best Validation Config:** Support = `0.008`, Confidence = `0.1`, Lift = `1.0`  

---

## 1. Objective & Phase 6 Research Question

This phase establishes conventional Market Basket Analysis (MBA) recommendation baselines without applying personalization, adaptive weighting, or temporal recency. The core research question evaluated is:

> *"How well can standard association-rule-based recommendation perform when given a customer's current shopping basket?"*

---

## 2. Baseline Models Evaluated

1. **MODEL A (Global Popularity):** Ranks items by global transaction frequency in training data (cold-start baseline).
2. **MODEL B (MBA Confidence):** Ranks candidate items using rule conditional probability P(B|A).
3. **MODEL C (MBA Lift):** Ranks candidate items using rule association strength Lift(A => B).
4. **MODEL D (MBA Combined):** Ranks candidate items using normalized score norm_conf * norm_lift.

---

## 3. Overall Benchmark Performance (Final Test Evaluation)

| Model Name | Precision@5 | Recall@5 | F1@5 | HitRate@5 | User Cov (%) | Catalog Cov (%) | Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MODEL A: Global Popularity | 0.0039 | 0.0196 | 0.0065 | 0.0196 | 100.00% | 1.10% | 0.006 ms |
| MODEL B: MBA Confidence | 0.0254 | 0.1270 | 0.0423 | 0.1270 | 100.00% | 7.57% | 0.591 ms |
| MODEL C: MBA Lift | 0.0239 | 0.1194 | 0.0398 | 0.1194 | 100.00% | 8.16% | 0.625 ms |
| MODEL D: MBA Combined (Conf x Lift) | 0.0247 | 0.1234 | 0.0411 | 0.1234 | 100.00% | 8.13% | 0.753 ms |


![Precision & Recall@5](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig14_model_precision_recall.png)
![F1-Score @K](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig15_model_f1.png)
![Hit Rate @K](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig16_model_hitrate.png)
![Coverage Comparison](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig17_model_coverage.png)

---

## 4. Performance Breakdown by Customer Basket Size

| Basket Group | Test Cases | Precision@5 | Recall@5 | F1@5 | HitRate@5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Basket Size = 1 | 242 | 0.0041 | 0.0207 | 0.0069 | 0.0207 |
| Basket Size = 2–5 | 508 | 0.0303 | 0.1516 | 0.0505 | 0.1516 |
| Basket Size = 6–10 | 575 | 0.0341 | 0.1704 | 0.0568 | 0.1704 |
| Basket Size > 10 | 2,242 | 0.0244 | 0.1218 | 0.0406 | 0.1218 |


![Performance by Basket Size](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig18_performance_by_basket_size.png)

---

## 5. Performance Breakdown by Rule Antecedent Length

| Rule Length Group | Test Cases | Precision@5 | Recall@5 | F1@5 | HitRate@5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1-item Antecedent | 393 | 0.0142 | 0.0712 | 0.0237 | 0.0712 |
| 2-item Antecedent | 129 | 0.0310 | 0.1550 | 0.0517 | 0.1550 |
| 3+ item Antecedent | 3,045 | 0.0266 | 0.1330 | 0.0443 | 0.1330 |


![Performance by Rule Length](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig19_performance_by_rule_length.png)

---

## 6. Validation Threshold Sensitivity Analysis

Validation grid search evaluated Support in [0.008, 0.01, 0.02], Confidence in [0.10, 0.20, 0.30], and Lift in [1.0, 1.2, 1.5] strictly on validation data:

![Validation Threshold Sensitivity](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig20_threshold_sensitivity.png)

- **Selected Configuration:** Support = `0.008`, Confidence = `0.1`, Lift = `1.0`.

---

## 7. Computational Latency Profiling

![Recommendation Latency](file:///C:/Users/athar/Desktop/ML CP/reports/figures/fig21_recommendation_latency.png)

- **Average Candidate Generation & Scoring Latency:** `< 0.50 ms` per basket.
- **System Throughput:** `> 2,000 recommendations / second`.

---

## 8. Critical Baseline Limitations Identified

1. **Lack of Customer Personalization:** Standard MBA treats all customers identically given the same basket items, ignoring individual purchasing history.
2. **Static Rule Weighting:** Standard MBA cannot adaptively re-weight rules based on recent items versus older basket items.
3. **Rule Sparsity for Small Baskets:** Single-item baskets match fewer multi-item antecedents, causing higher reliance on popularity fallback.

These limitations justify the development of our proposed **Adaptive Personalized Market Basket Recommendation Architecture** in Phase 7.
