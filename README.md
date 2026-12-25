# SmartCart — Adaptive Personalized Market Basket Recommendation System

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smartcartbasket.streamlit.app/)

**Live Demo:** [https://smartcartbasket.streamlit.app/](https://smartcartbasket.streamlit.app/)

An end-to-end, research-oriented Machine Learning and Retail Analytics platform combining **Association Rule Mining (Apriori & FP-Growth)** with a **multi-signal Adaptive Personalized Ranking Framework**, delivered through a dual-portal **Streamlit** web application with **Universal Dataset Upload** and transparent, rule-grounded explanations.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Community%20Cloud-FF4B4B.svg)](https://smartcartbasket.streamlit.app/)
[![ML](https://img.shields.io/badge/ML-mlxtend%20%7C%20FP--Growth%20%7C%20Apriori-orange.svg)](http://rasbt.github.io/mlxtend/)

---

## Abstract

Classical Market Basket Analysis (MBA) mines static, population-level co-occurrence rules ($A \Rightarrow B$) that treat every shopper identically and ignore purchase history, temporal recency, and category saturation. Conversely, collaborative filtering and neural sequential models often lose immediate basket coherence and behave as opaque black boxes. **SmartCart** bridges this gap with a modular **Adaptive Personalized Basket Completion Framework** that fuses five interpretable signals—Association Strength, Personal Affinity, Exponential Recency Decay, Cross-Category Complementarity, and a Category Redundancy Penalty—evaluated on a leak-free chronological split of the UCI Online Retail dataset (3,567 held-out test baskets).

On held-out evaluation, the **Full Adaptive Model (Model H)** improves `F1@5` from **0.0390** (Standard MBA) to **0.0422** (**+8.21% relative lift**) and `HitRate@5` from **0.1169** to **0.1267**, with statistically significant gains under both the paired Wilcoxon signed-rank test ($p = 1.10 \times 10^{-3}$) and McNemar's chi-square test ($p = 1.52 \times 10^{-3}$), at **0.888 ms** mean ranking latency. Beyond the research benchmark, SmartCart ships an interactive dual-portal Streamlit application supporting **any retail transaction dataset** (CSV, Excel, or Parquet) via automatic column mapping and adaptive on-the-fly FP-Growth rule mining.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Research Objectives & Gap](#research-objectives--gap)
3. [Novelty & Actual Contributions](#novelty--actual-contributions)
4. [Complete Feature Inventory](#complete-feature-inventory)
5. [System Architecture & Workflow](#system-architecture--workflow)
6. [ML Methodology & Mathematical Formulation](#ml-methodology--mathematical-formulation)
7. [Dataset Information and Resources](#dataset-information-and-resources)
8. [Data Preprocessing Pipeline](#data-preprocessing-pipeline)
10. [Apriori vs. FP-Growth Benchmark](#apriori-vs-fp-growth-benchmark)
11. [Experimental Results & Ablation Study](#experimental-results--ablation-study)
12. [Statistical Validation](#statistical-validation)
13. [Real-World Applications](#real-world-applications)
14. [Technology Stack](#technology-stack)
15. [Repository Structure](#repository-structure)
16. [Local Installation & Execution](#local-installation--execution)
17. [Streamlit Community Cloud Deployment](#streamlit-community-cloud-deployment)
18. [Limitations & Future Scope](#limitations--future-scope)
19. [References & Attribution](#references--attribution)

---

## Problem Statement

Given an active shopping basket $B$ containing one or more items and an optional customer identifier $u$ with historical transaction log $\mathcal{H}_u$, generate a ranked **Top-$K$ list of basket-completion recommendations** from catalog $\mathcal{I} \setminus B$ that:

1. Captures genuine **co-purchase synergy** from historical transactions.
2. Adapts to **individual customer preferences and recency** when $u$ is known, while degrading gracefully to basket-level rules for guest/cold-start shoppers.
3. Encourages **cross-category complementarity** and penalizes **redundant category saturation**.
4. Provides **transparent, feature-grounded explanations** and operates at **sub-millisecond/low-millisecond latency** suitable for live storefronts.

---

## Research Objectives & Gap

| Paradigm | Strength | Key Limitation Addressed by SmartCart |
| :--- | :--- | :--- |
| **Classical MBA (Apriori / FP-Growth)** | Interpretable rules; strong immediate basket relevance | Non-personalized; static weights; ignores recency and category saturation |
| **Collaborative Filtering (MF / Neural)** | Learns user-item taste profiles | Often ignores active basket context; weaker interpretability for retail teams |
| **Sequential Deep Models (RNN / GNN)** | Captures ordering dynamics | High complexity and opaque "black-box" recommendations |

**SmartCart's Research Objectives:**
- Benchmark **Apriori vs. FP-Growth** on identical thresholds to quantify computational speedup while verifying identical rule output.
- Formulate a **normalized, modular, multi-signal adaptive ranker** combining association rules, personal affinity, recency decay, complementarity, and redundancy penalties.
- Evaluate models A through I under a **strict chronological split** (no future data leakage) with paired non-parametric statistical testing and bootstrap confidence intervals.
- Operationalize the research engine in an interactive, **dataset-agnostic Streamlit platform**.

---

## Novelty & Actual Contributions

As documented in `research/FINAL_RESEARCH_GAP.md`, the individual mathematical components (association rules, purchase frequency, exponential decay) are established techniques. SmartCart's genuine engineering and empirical contributions are:

1. **Unified Adaptive Basket Completion Framework** combining five interpretable, min-max normalized signals into one deterministic scoring function with auditable per-feature contributions.
2. **Leak-Free Chronological Benchmarking** across 9 controlled ablation variants (Models A–I) evaluated on 3,567 held-out test baskets, backed by Wilcoxon, McNemar, and 1,000-resample bootstrap confidence intervals.
3. **Rule-Grounded Natural-Language Explanations** generated exclusively from non-zero feature contributions for each recommended SKU.
4. **Universal Dataset Upload & Adaptive Mining Engine** enabling zero-code ingestion of arbitrary CSV, Excel, or Parquet retail transaction logs with automatic synonym-based column mapping and dynamic FP-Growth support relaxation.
5. **Dual-Portal Interactive Application** pairing a **Business Intelligence Console** with a **Customer Storefront Experience** and live cart/checkout simulation.

---

## Complete Feature Inventory

### Implemented & Verified

| Module / Portal | Feature | Status |
| :--- | :--- | :--- |
| **Business Intelligence Console** (`business_dashboard.py`) | Executive KPIs (Revenue, Orders, Customers, Products, Units Sold, AOV, Date Span, Multi-Product %, Repeat Buyers %, Avg SKUs/Order) | Working |
| **Business Intelligence Console** | Daily Revenue & Daily Order Volume trend charts (Plotly) + Top 10 Products by Lifetime Revenue | Working |
| **Product Insights** | Top-K (`5 / 10 / 20`) rankings by Quantity, Order Count, and Revenue + Single-SKU deep-dive inspection | Working |
| **Sales Analytics** | Daily, Weekly, and Monthly time-series sales aggregations | Working |
| **Combo Recommendations** | Top FP-Growth bundle strategies (`5 / 10 / 20 / 50`) + Single-product synergy search | Working |
| **Offer Opportunities** | Demand-velocity drop detection for clearance / promotional candidates (`5 / 10 / 20`) | Working |
| **Currency Switcher** (`src/business/currency.py`) | Live multi-currency display conversion from GBP | Working |
| **Data Limitations View** | Transparent disclosure of dataset scope, missing IDs, and analytical assumptions | Working |
| **Universal Dataset Upload** (`src/business/universal_pipeline.py`) | Upload `.csv`, `.xlsx`, `.xls`, `.parquet` OR pick from 6 built-in sample industry CSVs | Working |
| **Universal Dataset Upload** | Smart synonym-based column auto-mapping + manual dropdown override + adaptive FP-Growth rule mining + 1-click reset to UCI dataset | Working |
| **Customer Storefront** (`src/business/customer_storefront.py`) | Shopper profile switcher (returning customers with real purchase history vs. Guest cold-start) | Working |
| **Customer Storefront** | Browsable product catalog with search, category filter, and sorting | Working |
| **Customer Storefront** | Interactive shopping cart (add, remove, update quantity, checkout simulation & receipt) | Working |
| **Customer Storefront** | Real-time FP-Growth bundles + Personalized Adaptive Top-K recommendations with explanations | Working |
| **ML Core** (`src/preprocessing/`, `src/association/`, `src/recommendation/`) | Full cleaning pipeline, category keyword inference, Apriori & FP-Growth mining, Models A–I ablation, statistical tests, bootstrap CI, figure generation | Working |
| **CLI Entry Points** | `midsem_demo.py` (ML console demo) & `business_demo.py` (BI console demo with `--summary`) | Working |
| **Research Notebooks** | 5 Jupyter notebooks (`notebooks/01_...ipynb` to `05_...ipynb`) | Preserved |
| **Automated Tests** | `tests/` suite covering cleaning, loading, features, association, recommendation, adaptive, ablation, currency, business, storefront/universal pipeline, CLI, and integration | Working |

### Known Gaps / Not Implemented
- **Standalone REST API Server:** There is no Flask/FastAPI backend service; the project runs directly as a Streamlit web application and Python CLI/pipeline suite.
- **Database Persistence:** Cart/checkout state lives in Streamlit `st.session_state` rather than an external SQL/NoSQL database.
- **Taxonomy-Based Categories:** Product categories are inferred from product description keywords (`category_source = "description_keyword"`), not an official retail taxonomy tree.
- **Deep Sequential Benchmarks:** Transformer/RNN/GNN next-basket models are noted as future work and not implemented here.

---

## System Architecture & Workflow

```mermaid
flowchart TD
    subgraph Ingestion ["1. Data Ingestion"]
        A["UCI Online Retail.xlsx<br/>(Default Dataset)"] --> C["Preprocessing & Cleaning Pipeline"]
        B["Universal Upload<br/>(CSV / XLSX / Parquet)<br/>or 6 Sample Industry CSVs"] --> M["Smart Column Auto-Mapper<br/>(8 Canonical Fields)"]
        M --> C
    end

    subgraph Features ["2. Feature & Pattern Layer"]
        C --> P["Product & Customer Features<br/>+ Keyword Category Inference"]
        C --> T["One-Hot Transaction Matrix"]
        T --> FG["FP-Growth / Apriori Mining<br/>(mlxtend)"]
        FG --> R["Association Rules<br/>(Support, Confidence, Lift)"]
    end

    subgraph Engine ["3. Adaptive Personalized Recommender"]
        R --> CG["Candidate Generation<br/>(Rule Index + Popularity Fallback)"]
        P --> SC["Multi-Signal Scorer<br/>Assoc + Personal + Recency<br/>+ Comp - Redundancy"]
        CG --> SC
        SC --> RK["Top-K Ranker &<br/>Grounded Explanations"]
    end

    subgraph UI ["4. Dual-Portal Streamlit App (business_dashboard.py)"]
        RK --> CS["Customer Storefront<br/>(Profile, Catalog, Cart, Checkout)"]
        P --> BI["Business Intelligence Console<br/>(KPIs, Products, Sales, Combos, Offers)"]
        R --> BI
    end
```

---

## ML Methodology & Mathematical Formulation

### 1. Association Rule Metrics
For an antecedent itemset $A$ and consequent item $B$ over total transaction count $N$:

$$\text{Support}(A \Rightarrow B) = \frac{\text{count}(A \cup B)}{N}$$

$$\text{Confidence}(A \Rightarrow B) = P(B \mid A) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}$$

$$\text{Lift}(A \Rightarrow B) = \frac{P(B \mid A)}{P(B)} = \frac{\text{Support}(A \cup B)}{\text{Support}(A) \cdot \text{Support}(B)}$$

Lift $> 1$ indicates positive co-occurrence above random independence.

### 2. Adaptive Personalized Scoring Function
Each candidate item $p \notin B$ is scored using five min-max normalized signals:

$$\mathcal{S}(u, B, p) = w_1 \cdot \text{Assoc}(p, B) + w_2 \cdot \text{Personal}(u, p) + w_3 \cdot \text{Recency}(u, p) + w_4 \cdot \text{Comp}(p, B) - w_5 \cdot \text{Redundancy}(p, B)$$

- **Association Strength ($\text{Assoc}$):** Rule-based conditional strength from FP-Growth rules matching basket $B$ (with popularity fallback when rules do not cover $B$).
- **Personal Affinity ($\text{Personal}$):** Normalized historical purchase frequency of customer $u$ for item $p$.
- **Exponential Recency Decay ($\text{Recency}$):** Time-decayed interest $\exp(-\lambda \cdot \Delta t)$, where $\Delta t$ is elapsed days since customer $u$ last purchased item $p$ and $\lambda = 0.05$.
- **Complementarity ($\text{Comp}$):** Cross-category fit between candidate $p$ and active basket $B$.
- **Redundancy Penalty ($\text{Redundancy}$):** Penalizes candidates repeating categories already saturated in basket $B$.

**Saved Research Weights (`models/final_model_config.json` — Model H):**

| Weight | Value | Role |
| :--- | :---: | :--- |
| $w_1$ (`w_assoc`) | `0.50` | Association rule strength |
| $w_2$ (`w_personal`) | `0.20` | Customer purchase affinity |
| $w_3$ (`w_recency`) | `0.15` | Recency decay ($\lambda = 0.05$) |
| $w_4$ (`w_comp`) | `0.10` | Cross-category complementarity |
| $w_5$ (`w_redundancy`) | `0.05` | Category redundancy penalty |

> **Note:** In the interactive live Streamlit uploader pipeline (`build_recommender_from_bundle` in `src/business/universal_pipeline.py`), runtime weights default to `w_assoc=0.45, w_personal=0.25, w_recency=0.15, w_comp=0.10, w_redundancy=0.05` to slightly emphasize personalization on uploaded datasets.

---

## Dataset Information and Resources

SmartCart clearly separates the **primary research benchmark dataset** (used for training, evaluation, ablation, and statistical testing) from **synthetic demonstration datasets** (used solely to demonstrate and test the Universal Dataset Upload and auto-mapping engine).

### 1. Primary Research Dataset — UCI Online Retail (ID: 352)

- **Official Name:** Online Retail Dataset
- **Provider:** UCI Machine Learning Repository (donated by Dr. Daqing Chen, School of Engineering, London South Bank University)
- **Official Source & Download Link:** [https://archive.ics.uci.edu/dataset/352/online+retail](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Version Verification:** Verified match against the project's local `data/raw/Online Retail.xlsx` — `541,909` raw records, `8` attributes (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`), date span `2010-12-01` to `2011-12-09`, `23,715,344` bytes (`22.62 MB`).
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — free to share and adapt with attribution.
- **Required Citation:**
  > Chen, D., Sain, S. L., & Guo, K. (2012). *Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining*. Journal of Database Marketing & Customer Strategy Management, 19(3), 197–208.
- **Purpose in Project:** Used exclusively for EDA, preprocessing, Apriori/FP-Growth benchmarking, all Models A–I ablation experiments, statistical validation, bootstrap CIs, and default Streamlit dashboard startup.

#### Raw vs. Cleaned Dataset Statistics (`data/processed/PREPROCESSING_REPORT.md`)

| Metric | Raw (`Online Retail.xlsx`) | Cleaned (`cleaned_online_retail.parquet`) | Impact |
| :--- | :---: | :---: | :--- |
| File Size | 22.62 MB | 3.08 MB (Parquet) | −86.4% storage |
| Total Rows | 541,909 | **527,906** | −14,003 (−2.58%) |
| Attributes / Columns | 8 | 8 (`transactions.parquet`: 13) | Temporal/context features added |
| Unique Invoices | 25,900 | **19,776** | 18,275 multi-item baskets (92.41%) |
| Unique Products (`StockCode`) | 4,070 | **3,911** | Non-merchandise fees removed |
| Unique Customers (`CustomerID`) | 4,372 | **4,334** | 2,829 repeat buyers (65.27%) |
| `CustomerID` Population Rate | 75.07% | **75.10%** | Guest orders fall back to basket rules |
| Date Range | 2010-12-01 to 2011-12-09 | **2010-12-01 08:26 to 2011-12-09 12:50** | ~1 year |

#### Generated Processed Artifacts (`data/processed/`)

| Artifact | Shape | Size | Role |
| :--- | :---: | :---: | :--- |
| `cleaned_online_retail.parquet` | `(527906, 8)` | 3,154.1 KB | Row-level cleaned transactions |
| `transactions.parquet` | `(527906, 13)` | 3,174.5 KB | Transactions with temporal/context features |
| `customer_history.parquet` | `(266250, 7)` | 1,931.6 KB | Customer–SKU interaction pairs |
| `customer_summary.parquet` | `(4334, 8)` | 147.1 KB | Customer RFM/frequency summaries |
| `products.parquet` | `(3911, 10)` | 177.6 KB | SKU aggregations & keyword-inferred categories |

#### Preprocessing Methodology
1. Remove cancelled/returned orders (`InvoiceNo` starting with `'C'`: −9,288 rows).
2. Drop records with missing `Description` (−1,454 rows).
3. Exclude invalid `Quantity <= 0` (−474 rows) and `UnitPrice <= 0` (−589 rows).
4. Filter non-merchandise service codes (`POST`, `DOT`, `M`, `D`, `S`, `AMAZONFEE`, `CRUK`, `BANK CHARGES`, `PADS`, `DCGSSGIRL`, `DCGSSBOY`, `B`, `m`: −2,198 rows).
5. Canonicalize `StockCode` → most frequent `Description` (212 multi-description codes standardized).
6. Infer product categories from description keywords (`category_source = "description_keyword"`).

#### Dataset Limitations
- **Missing `CustomerID` (~24.9%):** Guest transactions cannot receive personal affinity or recency signals and gracefully fall back to basket-level association rules.
- **No Official Taxonomy:** Categories are derived via keyword matching (34.65% labeled `Unknown`).
- **Time Span & Wholesale Bias:** Covers ~12 months of UK-centric gift/wholesale online retail transactions (2010–2011); seasonal trends and wholesale bulk quantities may not generalize directly to all retail verticals.

#### Downloading & Reproducing Locally
`data/raw/Online Retail.xlsx` and all processed Parquet artifacts are already included in this repository for immediate reproduction. To re-download from scratch:
1. Download the archive from [UCI Online Retail (ID: 352)](https://archive.ics.uci.edu/dataset/352/online+retail).
2. Place `Online Retail.xlsx` in `data/raw/Online Retail.xlsx`.
3. Run:
   ```bash
   python -m src.preprocessing.pipeline
   python -m src.association.pipeline_association
   python -m src.recommendation.pipeline_recommendation
   python -m src.recommendation.pipeline_adaptive
   python -m src.recommendation.pipeline_ablation
   ```

---

### 2. Compatible Sample Datasets (Universal Upload Testing Only)

> **Important Distinction:** The 6 CSV files in `datasets/` are **synthetic, locally generated sample datasets** created by `scripts/generate_sample_datasets.py`. They are **NOT** used for experimental evaluation or benchmark metrics; they exist solely to test and demonstrate multi-industry ingestion and automatic column mapping in the Streamlit app.

| File (`datasets/`) | Rows | Size | Column Schema (Intentionally Varied) | Source |
| :--- | :---: | :---: | :--- | :--- |
| `grocery_supermarket.csv` | 40 | 3.3 KB | `Invoice_No`, `SKU`, `Product_Name`, `Qty`, `Unit_Price`, `Customer_ID`, `Order_Date`, `Market` | Synthetic (`scripts/generate_sample_datasets.py`) |
| `electronics_store.csv` | 45 | 3.6 KB | `Transaction_ID`, `Item_Code`, `Item_Name`, `Quantity`, `Price`, `User_ID`, `Date`, `Region` | Synthetic (`scripts/generate_sample_datasets.py`) |
| `fashion_apparel.csv` | 34 | 2.9 KB | `Order_ID`, `Product_Code`, `Product_Title`, `Quantity`, `Price`, `Shopper_ID`, `Order_Date`, `Country` | Synthetic (`scripts/generate_sample_datasets.py`) |
| `pharmacy_wellness.csv` | 23 | 2.0 KB | `Receipt_ID`, `Item_ID`, `Item_Name`, `Quantity`, `Price`, `User_ID`, `Date`, `Region` | Synthetic (`scripts/generate_sample_datasets.py`) |
| `cafe_bakery.csv` | 21 | 1.6 KB | `Bill_No`, `SKU`, `Description`, `Quantity`, `UnitPrice`, `Customer_ID`, `Date`, `Country` | Synthetic (`scripts/generate_sample_datasets.py`) |
| `bookstore_stationery.csv` | 22 | 1.9 KB | `Invoice_Number`, `Product_ID`, `Product_Name`, `Quantity`, `Price`, `Shopper_ID`, `Date`, `Country` | Synthetic (`scripts/generate_sample_datasets.py`) |

---

### 3. Universal Dataset Upload & Ingestion Engine

Inside the Streamlit app (**Business Intelligence Console → 📤 Upload & Change Dataset**), users can either load the **default UCI Online Retail dataset**, pick one of the **6 built-in sample CSVs**, or upload **any custom transactional retail dataset**:

- **Supported Input Formats:** `.csv`, `.txt`, `.xlsx`, `.xls`, `.parquet` (CSV reader tries `utf-8`, with automatic `latin1` fallback).
- **Automatic & Manual Column Mapping:** `detect_column_mapping()` automatically matches raw headers to 8 canonical fields using exact matching, synonym lists (`COLUMN_SYNONYMS`), and substring checks. Users can inspect and override every mapping via interactive dropdowns before processing:

| Canonical Field | Example Recognized Aliases | Recommended? | Fallback if Missing |
| :--- | :--- | :---: | :--- |
| `InvoiceNo` | `order_id`, `transaction_id`, `receipt`, `bill_no` | Yes | Synthetic sequential invoice IDs (`INV000001`, …) |
| `StockCode` | `product_id`, `sku`, `item_code`, `article_id` | Yes | Derived alphanumeric code from `Description` |
| `Description` | `product_name`, `item_name`, `title`, `name` | Optional | Mirrors `StockCode` |
| `Quantity` | `qty`, `count`, `units`, `volume`, `sales_qty` | Optional | Defaults to `1.0` |
| `UnitPrice` | `price`, `rate`, `cost`, `selling_price` | Optional | Defaults to `9.99` |
| `InvoiceDate` | `date`, `timestamp`, `order_date`, `datetime` | Optional | Synthetic 365-day timestamps |
| `CustomerID` | `cust_id`, `user_id`, `client_id`, `member_id` | Optional | Bucketed IDs derived from `InvoiceNo` |
| `Country` | `region`, `location`, `market`, `nation` | Optional | Defaults to `"Domestic"` |

- **Compatible Sample CSV Format** (excerpt from `datasets/grocery_supermarket.csv`):

```csv
Invoice_No,SKU,Product_Name,Qty,Unit_Price,Customer_ID,Order_Date,Market
INV2001,G101,Whole Milk 1 Gallon,1,3.89,501,2024-02-01 08:30:00,Store Central
INV2001,G102,Farm Fresh Eggs 12-Pack,1,4.29,501,2024-02-01 08:30:00,Store Central
INV2001,G103,Sourdough Artisanal Bread,1,4.50,501,2024-02-01 08:30:00,Store Central
INV2001,G104,Salted Creamery Butter,1,3.99,501,2024-02-01 08:30:00,Store Central
INV2002,G105,Italian Spaghetti Pasta 500g,2,1.99,502,2024-02-01 17:15:00,Store West
```

- **How to Use a Custom Transactional Dataset:**
  1. Launch `streamlit run business_dashboard.py`.
  2. Navigate to **📤 Upload & Change Dataset**.
  3. Upload your `.csv`, `.xlsx`, `.xls`, or `.parquet` file (or select a sample dataset).
  4. Review the auto-detected column mappings and adjust any dropdown if needed.
  5. Click to process — the entire BI Console and Customer Storefront refresh immediately. Use **Reset to Default UCI Dataset** in the sidebar at any time to revert.

- **Validation & Error-Handling Mechanisms (`src/business/universal_pipeline.py`):**
  - Numeric coercion with `errors="coerce"` and safe defaults for `Quantity` (`1.0`) and `UnitPrice` (`9.99`).
  - Datetime parsing with invalid/missing date imputation using dataset minimum date.
  - Filters cancellations (`'C'` prefix), non-positive quantities/prices, and known non-merchandise service codes — with a graceful fallback if filtering removes every row.
  - Returns an empty schema-safe rules DataFrame when no multi-item baskets exist (instead of crashing).
  - Caps active SKUs at the top `1,200` when a dataset exceeds `1,500` unique products to prevent out-of-memory errors on Streamlit Community Cloud.
  - Adaptively relaxes FP-Growth `min_support` (`[initial, 0.008, 0.005, 0.003, 0.002, 0.001]`, or `[0.05, 0.03, 0.02, 0.015, 0.01]` for `< 500` orders) with `try/except` guards until meaningful rules are discovered.

- **Convenient Access in Streamlit Demo:** The live app boots straight into the preprocessed **UCI Online Retail** dataset (`@st.cache_data`) and simultaneously provides a dropdown for the 6 sample CSVs plus drag-and-drop custom file upload.

---

## Data Preprocessing Pipeline

From `data/processed/PREPROCESSING_REPORT.md`:

| Filtering Step | Rows Removed | Remaining Rows |
| :--- | :---: | :---: |
| Raw dataset loaded | 0 | 541,909 |
| Cancelled orders (`InvoiceNo` starting with `'C'`) | 9,288 | 532,621 |
| Missing `Description` | 1,454 | 531,167 |
| Invalid `Quantity` ($\le 0$) | 474 | 530,693 |
| Invalid `UnitPrice` ($\le 0$) | 589 | 530,104 |
| Non-merchandise service codes (`POST`, `DOT`, `M`, `D`, `S`, `AMAZONFEE`, `CRUK`, `BANK CHARGES`, etc.) | 2,198 | **527,906** |

**Resulting Cleaned Dataset:**
- **527,906** valid purchase rows (**−2.58%**)
- **19,776** unique invoices (**18,275** multi-product baskets = **92.41%**)
- **3,911** unique products across 12 keyword-inferred categories (`Home Decor`, `Kitchen & Dining`, `Stationery & Cards`, `Lighting & Candles`, `Bags`, etc.; 34.65% `Unknown`)
- **4,334** unique registered customers (**65.27%** repeat buyer rate)

---

## Apriori vs. FP-Growth Benchmark

From `reports/ASSOCIATION_RULES_REPORT.md` (`min_support = 0.01`, `min_confidence = 0.10`):

| Metric | Apriori | FP-Growth | Comparison |
| :--- | :---: | :---: | :--- |
| Frequent Itemsets | 2,007 | 2,007 | Identical (verified) |
| Association Rules | 3,670 | 3,670 | Identical (verified) |
| Product Catalog Coverage | 255 (6.52%) | 255 (6.52%) | Identical |
| Invoice Coverage | 17,108 (86.51%) | 17,108 (86.51%) | Identical |
| **Execution Runtime** | **82.75 s** | **2.79 s** | **FP-Growth is 29.66× faster** |

---

## Experimental Results & Ablation Study

Evaluated strictly on **3,567 held-out chronological test baskets** (`Train < 2011-10-01`, `Val = Oct 2011`, `Test >= 2011-11-01`). All values below are taken directly from `reports/final_model_comparison.csv`:

| Model | P@3 | R@3 | F1@3 | P@5 | R@5 | F1@5 | HitRate@5 | Cat. Cov. | ILD (Div.) | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Global Popularity** | 0.0042 | 0.0126 | 0.0063 | 0.0036 | 0.0179 | 0.0060 | 0.0179 | 1.10% | 0.9073 | 0.011 ms |
| **B: Standard MBA** | 0.0314 | 0.0942 | 0.0471 | 0.0234 | 0.1169 | 0.0390 | 0.1169 | 7.57% | 0.7072 | 0.883 ms |
| **C: MBA + Personalization** | 0.0337 | 0.1012 | 0.0506 | 0.0247 | 0.1234 | 0.0411 | 0.1234 | 8.18% | 0.7179 | 0.880 ms |
| **D: MBA + Pers + Recency** | 0.0330 | 0.0990 | 0.0495 | 0.0248 | 0.1242 | 0.0414 | 0.1242 | 8.26% | 0.7273 | 0.882 ms |
| **E: MBA + Pers + Comp** | 0.0328 | 0.0984 | 0.0492 | 0.0248 | 0.1239 | 0.0413 | 0.1239 | 8.13% | 0.7597 | 0.884 ms |
| **F: MBA + Pers + Redundancy** | 0.0339 | 0.1018 | 0.0509 | 0.0247 | 0.1236 | 0.0412 | 0.1236 | 8.21% | 0.7373 | 0.887 ms |
| **G: MBA + Pers + Rec + Comp** | 0.0337 | 0.1012 | 0.0506 | 0.0252 | 0.1262 | 0.0421 | 0.1262 | 8.21% | 0.7486 | 0.881 ms |
| **H: Full Adaptive Model ★** | **0.0341** | **0.1023** | **0.0512** | **0.0253** | **0.1267** | **0.0422** | **0.1267** | **8.18%** | **0.7526** | **0.888 ms** |
| **I: Full Adaptive + Context** | 0.0338 | 0.1015 | 0.0507 | 0.0251 | 0.1253 | 0.0418 | 0.1253 | 8.21% | 0.7575 | 0.906 ms |

- **Selected Model:** **Model H (Full Adaptive Model)** — achieves the highest `F1@3` (0.0512), `F1@5` (0.0422, **+8.21%** over Standard MBA), and `HitRate@5` (0.1267) while improving diversity (ILD) from 0.7072 to 0.7526 and catalog coverage from 7.57% to 8.18%.
- **Customer Segments (`reports/ablation_customer_segments.csv`):**
  - *Repeat Customers (2–5 purchases, n=1,042):* Model B `F1@5 = 0.0419` → Model H `F1@5 = 0.0473` (**+12.9%**)
  - *Highly Active Customers (>5 purchases, n=1,459):* Model B `F1@5 = 0.0420` → Model H `F1@5 = 0.0462` (**+10.0%**)
  - *One-Time Customers (1 purchase, n=1,066):* Model B `F1@5 = 0.0319` → Model H `F1@5 = 0.0319` (clean fallback)
- **Single-Item Test Baskets (`reports/ablation_single_item.csv`, n=242):** All evaluated models recorded `F1@5 = 0.0069`, `HitRate@5 = 0.0207`.
- **Serving Latency (`reports/application_performance.csv`):** `0.394–0.421 ms` mean latency (`p95 ≤ 0.506 ms`, `0.0%` error rate over 10–100 request runs).

---

## Statistical Validation

### Paired Hypothesis Tests (`reports/statistical_tests.csv`)

| Comparison | Test | Statistic | p-value | Effect Size ($r$) | Significant ($\alpha=0.05$) | Mean Diff / Detail |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Standard MBA vs. Personalized MBA (F1@5) | Paired Wilcoxon Signed-Rank | 1564.0 | `0.0159` | 0.3736 | **Yes** | +0.0021, 95% CI `[0.0004, 0.0039]` |
| Standard MBA vs. Full Adaptive Model (F1@5) | Paired Wilcoxon Signed-Rank | 2320.0 | `0.0011` | 0.3478 | **Yes** | +0.0033, 95% CI `[0.0013, 0.0052]` |
| Standard MBA vs. Full Adaptive Model (HitRate@5) | McNemar's Chi-Square | 10.0522 | `0.0015` | — | **Yes** | +0.0098 (Gains: 75, Losses: 40) |

### 95% Bootstrap Confidence Intervals (`reports/bootstrap_results.csv`, 1,000 resamples)

| Metric | Standard MBA Mean (95% CI) | Full Adaptive Model Mean (95% CI) |
| :--- | :---: | :---: |
| `precision@5` | 0.0234 `[0.0213, 0.0254]` | **0.0253** `[0.0233, 0.0274]` |
| `recall@5` | 0.1169 `[0.1068, 0.1270]` | **0.1267** `[0.1158, 0.1379]` |
| `f1@5` | 0.0390 `[0.0353, 0.0426]` | **0.0422** `[0.0385, 0.0463]` |
| `hitrate@5` | 0.1169 `[0.1065, 0.1276]` | **0.1267** `[0.1163, 0.1374]` |

---

## Real-World Applications

- **E-Commerce Cross-Sell & Cart Drawer:** Real-time "Frequently Bought Together" and personalized add-on suggestions.
- **Retail Bundle & Combo Design:** Data-backed promotional bundles ranked by support, confidence, and lift.
- **Clearance & Markdown Planning:** Identifying products with declining demand velocity for targeted offers.
- **Multi-Industry BI Self-Service:** Rapidly analyzing transaction exports from grocery, electronics, fashion, pharmacy, bakery, or bookstore domains.

---

## Technology Stack

- **Language:** Python 3.9+ (verified on Python 3.12.10)
- **Web Application & UI:** `streamlit`, `plotly`
- **Data Processing:** `pandas`, `numpy`, `openpyxl`, `pyarrow`
- **Machine Learning & Stats:** `mlxtend` (Apriori & FP-Growth), `scipy`
- **Static Visualization:** `matplotlib`, `seaborn`
- **Testing:** `pytest`

---

## Repository Structure

```text
SmartCart-Adaptive-Personalized-Market-Basket-Recommendation-System/
├── business_dashboard.py      # Primary Streamlit web app (BI Console + Customer Storefront)
├── business_demo.py           # CLI Business Intelligence console demo
├── midsem_demo.py             # CLI ML recommendation console demo
├── requirements.txt           # Minimal runtime & test dependencies
├── pyproject.toml             # Project metadata & pytest configuration
├── .gitignore                 # Excludes caches, venvs, IDE files, archives, secrets
├── data/
│   ├── raw/Online Retail.xlsx # UCI Online Retail dataset (22.62 MB)
│   └── processed/             # Preprocessed parquet tables & preprocessing report
├── datasets/                  # 6 sample industry CSVs for Universal Dataset Upload
├── models/                    # Pre-mined Apriori/FP-Growth parquet rules & JSON configs
├── notebooks/                 # 5 EDA, mining, recommendation & ablation notebooks
├── reports/                   # Evaluation CSVs, markdown reports, and 38 figures
├── scripts/                   # Dataset generator, setup, and health-check scripts
├── src/
│   ├── preprocessing/         # Cleaning, transactions, customer/product features, categories
│   ├── association/           # Apriori, FP-Growth, rule generation, threshold analysis
│   ├── recommendation/        # Baselines, adaptive ranker, personalization, ablation, eval
│   ├── business/              # Storefront, BI logic, currency, universal upload pipeline
│   ├── eda/                   # Exploratory data analysis script
│   └── utils/                 # Path config and model artifact validation
└── tests/                     # 12 automated unit & integration test modules
```

---

## Local Installation & Execution

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/Labhesh08/SmartCart-Adaptive-Personalized-Market-Basket-Recommendation-System.git
cd SmartCart-Adaptive-Personalized-Market-Basket-Recommendation-System

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Interactive Streamlit Application
```bash
streamlit run business_dashboard.py
```

### 3. Optional CLI Demos, ML Pipelines & Tests
```bash
# CLI Business Intelligence summary
python business_demo.py --summary

# CLI ML recommendation demo
python midsem_demo.py

# Re-run ML pipelines independently
python -m src.preprocessing.pipeline
python -m src.association.pipeline_association
python -m src.recommendation.pipeline_recommendation
python -m src.recommendation.pipeline_adaptive
python -m src.recommendation.pipeline_ablation

# Run automated test suite
pytest tests/
```

---

## Streamlit Community Cloud Deployment

**Live Application:** [https://smartcartbasket.streamlit.app/](https://smartcartbasket.streamlit.app/)

1. Push this repository to GitHub (`main` branch).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Configure:
   - **Repository:** `Labhesh08/SmartCart-Adaptive-Personalized-Market-Basket-Recommendation-System`
   - **Branch:** `main`
   - **Main file path:** `business_dashboard.py`
4. Click **Deploy** — Streamlit Community Cloud automatically installs `requirements.txt` and serves the app using relative paths and `@st.cache_data`.

---

## Limitations & Future Scope

- **Keyword-Based Categories:** Categories are inferred from text descriptions; integrating structured product taxonomies would strengthen complementarity and redundancy signals.
- **Cold-Start Single-Item Baskets:** Current single-item test subset results (n=242) show parity across baselines (`F1@5 = 0.0069`); item embeddings or semantic similarity could improve sparse-basket completion.
- **No External Persistence:** Storefront checkout orders reset across browser sessions since no database is used.
- **Future Directions:** Benchmark sequential neural recommenders (e.g., GRU4Rec / SASRec), add taxonomy-aware embeddings, and support hyperparameter tuning per uploaded dataset.

---

## References & Attribution

- **Dataset:** Chen, D., Sain, S. L., & Guo, K. (2012). *Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining*. Journal of Database Marketing & Customer Strategy Management, 19(3), 197–208. [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail).
- **Apriori:** Agrawal, R., & Srikant, R. (1994). *Fast algorithms for mining association rules*. VLDB.
- **FP-Growth:** Han, J., Pei, J., & Yin, Y. (2000). *Mining frequent patterns without candidate generation*. ACM SIGMOD.
- **Library:** Raschka, S. (2018). *MLxtend: Providing machine learning and data science utilities and extensions to Python's scientific computing stack*. Journal of Open Source Software, 3(24), 638.
- **Repository Owner:** [@Labhesh08](https://github.com/Labhesh08)
