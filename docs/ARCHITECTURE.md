# System Architecture & Technical Design

This document details the architectural layout, pipeline flows, and component interaction models for the **Adaptive Personalized Market Basket Recommendation System**.

---

## 1. High-Level System Architecture

The framework is structured into two distinct execution flows:
1. **Offline ML Research Pipeline**: Data cleaning, feature calculation, FP-Growth association rule mining, parameter tuning, and chronological ablation validation.
2. **Online Recommendation Service & Web Application**: Real-time HTTP REST API, SQLite database, Recommendation Engine Singleton, and glassmorphism web interface.

```mermaid
graph TD
    subgraph Offline ML Pipeline
        A["UCI Online Retail.xlsx"] --> B["Preprocessing & Cleaning (src/preprocessing/)"]
        B --> C["Processed Datasets (data/processed/)"]
        C --> D["FP-Growth Association Mining (src/association/)"]
        C --> E["Customer Affinity & Recency Calculator (src/recommendation/)"]
        D --> F["Association Rules Artifacts (models/fpgrowth_rules.parquet)"]
        E & D --> G["Ablation & Hyperparameter Tuning (src/recommendation/)"]
        G --> H["Frozen Model Configuration (models/final_model_config.json)"]
    end

    subgraph Online Web Application
        F & H --> I["Recommendation Service Singleton (app/services/recommendation_service.py)"]
        J["SQLite Database (database/app.db)"] --> K["Flask REST API Routes (app/routes/)"]
        I --> K
        K --> L["Interactive Web Interface (templates/ & static/)"]
    end
```

---

## 2. Offline ML Research Pipeline Flow

```mermaid
sequenceDiagram
    autonumber
    participant Raw as Online Retail.xlsx
    participant Pre as Preprocessing Pipeline
    participant Mine as FP-Growth Miner
    participant Eval as Evaluation Engine
    participant Config as Model Config

    Raw->>Pre: Execute data cleaning & customer transaction aggregation
    Pre->>Mine: Produce cleaned_online_retail.parquet & products.parquet
    Mine->>Mine: Mine frequent itemsets (min_sup=0.008) & generate rules
    Mine->>Config: Save models/fpgrowth_rules.parquet
    Pre->>Eval: Chronological Train (Dec 2010–Oct 2011) / Test (Nov–Dec 2011) split
    Eval->>Config: Select Model G weights & save models/final_model_config.json
```

---

## 3. Online Real-Time Recommendation Pipeline Flow

```mermaid
sequenceDiagram
    autonumber
    participant User as Web Browser / Client
    participant API as Flask REST API (/api/recommendations)
    participant RecService as Recommendation Service Singleton
    participant Ranker as Multi-Signal Adaptive Ranker
    participant DB as SQLite DB (RECOMMENDATION_LOGS)

    User->>API: POST /api/recommendations {customer_id, cart, top_k}
    API->>RecService: get_recommendations(customer_id, cart_stock_codes, top_k)
    RecService->>Ranker: Check Cold-Start Hierarchy (Case A -> E)
    Ranker->>Ranker: Compute S_adaptive = w1*S_assoc + w2*S_aff + w3*S_rec + w4*S_comp - w5*P_red
    Ranker->>RecService: Top-K recommendations + natural-language reasons
    RecService->>DB: Log request to RECOMMENDATION_LOGS table
    RecService->>API: Return JSON response
    API->>User: Render real-time recommendation widget & explanations
```

---

## 4. Cold-Start Hierarchy Logic

The recommendation engine dynamically adapts to varying degrees of customer and cart information:

| Case | Scenario | Primary Strategy | Fallback Strategy |
| :--- | :--- | :--- | :--- |
| **Case A** | Known Customer + Active Cart | **Full Adaptive Model** ($S_{\text{adaptive}}$) | Standard MBA if rules un-matched |
| **Case B** | Missing Customer ID + Active Cart | **Basket-based MBA** ($S_{\text{assoc}} \cdot S_{\text{comp}}$) | Category Popularity |
| **Case C** | Known Customer + Empty Cart | **Personal Purchase Affinity & Recency** | Global Popularity |
| **Case D** | Unmatched Cart Items / Unknown StockCode | **Popularity Fallback** | Global Popularity |
| **Case E** | Empty Basket + No Customer | **Global Popularity** | Top Historical Best-Sellers |

---

## 5. Scoring Mathematical Formulation

For candidate product $p$, active basket $B$, customer $c$, and frozen weights $\mathbf{w} = [0.50, 0.20, 0.15, 0.10, 0.05]$:

$$S_{\text{adaptive}}(p \mid B, c) = w_1 \cdot \hat{S}_{\text{assoc}}(p, B) + w_2 \cdot \hat{S}_{\text{personal}}(p, c) + w_3 \cdot \hat{S}_{\text{recency}}(p, c) + w_4 \cdot \hat{S}_{\text{comp}}(p, B) - w_5 \cdot \hat{P}_{\text{redundancy}}(p, B)$$

Where each component score is normalized to $[0, 1]$ before linear weighted aggregation.
