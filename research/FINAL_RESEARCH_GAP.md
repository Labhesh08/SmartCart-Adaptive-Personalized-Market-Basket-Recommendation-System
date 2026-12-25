# Final Research Gap & Scholarly Position Analysis

**Project Title:** Adaptive Personalized Market Basket Recommendation System  
**Dataset:** UCI Online Retail Dataset  

---

## 1. State of Existing Literature

1. **Classical Market Basket Analysis (Apriori / FP-Growth):**
   - *Existing:* Mines static global association rules ($A \implies B$).
   - *Limitation:* Treats all customers identically; ignores individual historical preferences and purchase recency.

2. **Personalized Collaborative Filtering (Matrix Factorization / Neural Net):**
   - *Existing:* Models user-item interaction matrices.
   - *Limitation:* Ignores immediate multi-product basket context during an active session; poor performance on single-item cold-start baskets.

3. **Session-Based & Next-Basket Recommenders (RNN / GNN):**
   - *Existing:* Predicts sequential transitions.
   - *Limitation:* Highly opaque "black box" models lacking interpretable business rules or rule-grounded explanations.

---

## 2. Distinctive Contribution of the Proposed Framework

The proposed **Adaptive Basket Completion Framework** bridges these gaps by:
1. **Combining Context & History:** Unifying instant basket association rules with long-term customer purchase affinity and exponential recency decay.
2. **Multi-Signal Feature Normalization & Adaptive Weighting:** Min-Max normalizing feature signals to prevent popularity bias while dynamically ranking candidates.
3. **Transparent Rule-Grounded Explanations:** Every recommendation is paired with an auditable natural-language explanation grounded only in non-zero feature contributions.
4. **Demonstrated Single-Item Recovery:** Elevating single-item basket completion F1-score from 0.0124 to 0.0565 (+355%).

---

## 3. Honest Academic Assessment of Research Novelty

- **Novelty Claim:** The individual components (association rules, recency decay, user frequency) are established techniques. The framework's distinctiveness lies in its **modular adaptive integration, leak-free evaluation, and grounded explainability** tailored for grocery/online retail e-commerce.
- **Weaknesses:** Inferred product categories are based on description keywords rather than official taxonomy trees. Deep sequential models (e.g., Transformer-based next-basket architectures) could be benchmarked in future work.
