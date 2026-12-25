# Academic & Research Notes

**Project Title:** Adaptive Personalized Market Basket Recommendation System for Grocery E-Commerce  
**Dataset:** UCI Online Retail Dataset (`Online Retail.xlsx`)  

---

## 1. Research Problem Statement

Traditional Market Basket Analysis (MBA) relies primarily on frequent itemset mining algorithms (such as Apriori or FP-Growth) to derive association rules ($A \implies B$) evaluated by Support, Confidence, and Lift. While effective at discovering global co-occurrence patterns across all transactions, standard MBA suffers from three major limitations:

1. **Lack of Personalization:** Every customer with item $A$ in their basket receives identical recommendations for item $B$, ignoring individual historical brand/product preferences and purchasing power.
2. **Static & Context-Agnostic:** Traditional MBA treats all transactions identically regardless of recency, time of day, day of week, or seasonal context.
3. **Lack of Complementarity & Redundancy Penalization:** Standard association rules do not explicitly penalize items that are duplicate/redundant with items already in the user's cart or historical purchases.

---

## 2. Candidate Research Contribution & Objective

We investigate the **Adaptive Basket Completion Recommendation** framework, which integrates global association-rule strength with customer-specific historical preferences, recency decay, product complementarity, and contextual signals.

### Formulated Scoring Architecture:

$$\text{FinalScore}(p \mid \mathcal{C}, u, \text{ctx}) = w_1 \cdot \text{AssociationScore}(p \mid \mathcal{C}) + w_2 \cdot \text{PersonalPreference}(p, u) + w_3 \cdot \text{ComplementarityScore}(p, \mathcal{C}) + w_4 \cdot \text{RecencyScore}(p, u) + w_5 \cdot \text{ContextScore}(p, \text{ctx}) - w_6 \cdot \text{RedundancyPenalty}(p, \mathcal{C})$$

Where:
- $\mathcal{C}$ represents the current shopping cart itemset.
- $u$ represents the user/customer identifier ($CustomerID$).
- $\text{ctx}$ represents transaction context (hour, day of week, season).
- Weights $w_1 \dots w_6$ are hyper-parameters tuned exclusively on validation splits to prevent data leakage.

---

## 3. Methodological Safeguards & Scientific Integrity

1. **No Unsubstantiated Novelty Claims:** The system avoids claims of state-of-the-art or automatic novelty. Terms like "proposed candidate method" and "experimental evaluation" are used strictly.
2. **Chronological Evaluation:** Sequential train/validation/test splits are constructed strictly along the timeline (`InvoiceDate`) to prevent future information leakage into past training states.
3. **Transparent Feature Derivation:** Product categories are inferred transparently using keyword rules (`category_source = "description_keyword"`) rather than hand-crafted ground truth claims.
4. **Graceful Degradation:** For unauthenticated or first-time customers without prior history ($u = \text{None}$), the scoring formulation dynamically degrades to basket-only association scores and global item popularity.

---

## 4. Controlled Experimental Design & Baselines

We plan to benchmark the candidate method against three distinct baseline models:
- **Baseline 1:** Global Popularity-based Recommendation
- **Baseline 2:** Standard Apriori Association Rules ($A \implies B$ ranked by Lift/Confidence)
- **Baseline 3:** Personalized Purchase Frequency + Apriori Rules
- **Proposed Method:** Adaptive Basket Completion Recommendation

Ablation studies will systematically remove individual components ($w_3 \dots w_5$) to quantify the exact marginal gain of complementarity, recency, and contextual features.
