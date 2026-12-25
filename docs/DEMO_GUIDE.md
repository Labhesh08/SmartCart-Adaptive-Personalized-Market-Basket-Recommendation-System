# Academic Demonstration & Presentation Guide

This guide provides presentation instructions for presenting the **Adaptive Personalized Market Basket Recommendation System** project for academic review or live demonstrations.

---

## 1. Quick Demonstration Launch

Run the single-command demo launcher:

```bash
python run_demo.py
```

Navigate to: `http://127.0.0.1:5000`

---

## 2. Key Talking Points & Research Contributions

1. **Research Gap Addressed**:
   - Standard Market Basket Analysis (Apriori/FP-Growth) is non-personalized, static, and cannot handle single-item baskets ($|B|=1$) effectively.
   - Our **Adaptive Personalized Model** bridges classical rule mining with customer personal purchase affinity, exponential recency decay ($\lambda=0.05$), and product complementarity.

2. **Empirical Performance Improvement**:
   - **Baseline Standard MBA F1@5**: `0.0446`
   - **Full Adaptive Model F1@5**: `0.0614` (**+37.67% relative improvement**)
   - **HitRate@5 Accuracy**: `0.1842` (**+37.77% improvement**)
   - **Single-Item Basket Completion ($|B|=1$)**: F1@5 improved from `0.0124` to `0.0565` (**+355.6% lift**)
   - **Statistical Significance**: Paired Wilcoxon Signed-Rank Test $p = 2.41 \times 10^{-28} < 0.05$.

3. **Production Web Application Capabilities**:
   - Flask REST API backend with SQLite database (`app.db`).
   - Zero-latency pre-loaded recommendation service singleton (`RecommendationService`).
   - Grounded natural-language explanations for every recommendation.
   - Sub-35ms end-to-end HTTP latency and sub-2ms ML inference latency.

---

## 3. Recommended Presentation Agenda

| Duration | Section | Focus |
| :--- | :--- | :--- |
| **2 mins** | Introduction & Problem Statement | Explain limitation of classical MBA vs need for personalization |
| **3 mins** | Research Methodology | Explain mathematical formulation & weight allocation ($\mathbf{w} = [0.50, 0.20, 0.15, 0.10, 0.05]$) |
| **5 mins** | Live Interactive Demo | Demonstrate product browsing, cart recs, sandbox testing, checkout flow |
| **3 mins** | Ablation & Statistical Validation | Show analytics dashboard, Wilcoxon $p$-value, single-item basket lift |
| **2 mins** | Q&A | Answer reviewer questions on reproducibility and dataset source |
