# Preprocessing & Data Cleaning Report

**Project Title:** Adaptive Personalized Market Basket Recommendation System  
**Pipeline Run Date:** 2026-08-15  
**Raw Source File:** `data/raw/Online Retail.xlsx`  

---

## 1. Summary of Data Filtering Decisions

| Filtering Step | Criteria / Rationale | Rows Removed | Remaining Rows |
| :--- | :--- | :--- | :--- |
| **Raw Dataset Loaded** | Initial state of dataset | 0 | 541,909 |
| **Cancellations ('C' prefix)** | Removed returned items / cancelled orders (`InvoiceNo` starts with 'C') | 9,288 | 532,621 |
| **Missing Description** | Dropped invalid items missing description (0.27%) | 1,454 | 531,167 |
| **Invalid Quantity ($\le 0$)** | Excluded negative/zero quantities for positive purchase basket mining | 474 | 530,693 |
| **Invalid Price ($\le 0$)** | Excluded zero/negative unit prices (bad debts, sample gifts, admin logs) | 589 | 530,104 |
| **Non-Merchandise Service Codes** | Filtered service stock codes (`POST`, `DOT`, `M`, `D`, `S`, `AMAZONFEE`, `CRUK`, `BANK CHARGES`, etc.) | 2,198 | **527,906** |

---

## 2. Before vs. After Dataset Statistics

| Metric | Raw Dataset | Cleaned Dataset | Change / Impact |
| :--- | :--- | :--- | :--- |
| **Total Rows** | 541,909 | **527,906** | -14,003 rows (-2.58%) |
| **Unique Invoices / Transactions** | 25,900 | **19,776** | 18,275 multi-product baskets (92.41%) |
| **Unique StockCodes (Products)** | 4,070 | **3,911** | Service codes removed, canonical product mappings created |
| **StockCodes with Multi-Descriptions** | N/A | **212** | Standardized to most frequent description per StockCode |
| **Unique Registered Customers** | 4,372 | **4,334** | 2,829 repeat customers (65.27% repeat rate) |
| **CustomerID Population Rate** | 75.07% | **75.10%** | Non-registered orders gracefully fallback to basket rules |
| **Date Range** | Dec 1, 2010 - Dec 9, 2011 | **2010-12-01 08:26:00 to 2011-12-09 12:50:00** | 1 year and 9 days |

---

## 3. Product Category Inference Distribution

*Note: Categories derived transparently from product descriptions (`category_source = "description_keyword"`).*

| Category | Product Count | Percentage of Catalog |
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

---

## 4. Generated Output Files

1. `data/processed/cleaned_online_retail.parquet`: Full row-level cleaned transaction records.
2. `data/processed/transactions.parquet`: Invoice-level contextualized transactions with extracted temporal/context features (`Hour`, `DayOfWeek`, `Month`, `Season`).
3. `data/processed/products.parquet`: Product-level features, total sales demand, average price, and inferred categories.
4. `data/processed/customer_summary.parquet`: Customer summary statistics (`total_transactions`, `total_items`, `purchase_frequency`, `days_since_last_transaction`).
5. `data/processed/customer_history.parquet`: Customer-product pair historical purchase occurrences for personalization features.

---

## 5. Pipeline Validation Status

- **Data Integrity:** All zero/negative quantities, price anomalies, cancellations, and non-merchandise fees filtered cleanly.
- **Product Mapping:** Deterministic canonical mapping applied across all StockCodes.
- **Personalization Feasibility:** Verified with 4,338 distinct customers and 266,250 customer-product interaction pairs.
