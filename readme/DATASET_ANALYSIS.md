# Dataset Analysis Report

**Project Title:** Adaptive Personalized Market Basket Recommendation System for Grocery E-Commerce  
**Dataset Analyzed:** UCI Online Retail Dataset (`Online Retail.xlsx`)  
**File Location:** `c:\Users\athar\Desktop\ML CP\Online Retail.xlsx`  
**Date of Analysis:** August 15, 2026  

---

## 1. Executive Summary & File Overview

| Metric | Value |
| :--- | :--- |
| **File Name** | `Online Retail.xlsx` |
| **Sheet Name** | `Online Retail` |
| **Total Rows** | 541,909 |
| **Total Columns** | 8 |
| **Date Range** | December 1, 2010 (08:26) to December 9, 2011 (12:50) |
| **Unique Invoices** | 25,900 (19,960 valid sales transactions) |
| **Unique StockCodes (Products)** | 4,070 |
| **Unique Descriptions** | 4,223 |
| **Unique CustomerIDs** | 4,372 (non-null) |

---

## 2. Schema and Data Types

| Column Name | Data Type | Missing Count | Missing % | Description |
| :--- | :--- | :--- | :--- | :--- |
| `InvoiceNo` | `object` (string) | 0 | 0.00% | 6-digit transaction ID. If prefixed with 'C', indicates a cancellation. |
| `StockCode` | `object` (string) | 0 | 0.00% | 5-digit product/item code, sometimes followed by a letter variant. |
| `Description` | `object` (string) | 1,454 | 0.27% | Product name / textual description. |
| `Quantity` | `int64` | 0 | 0.00% | Quantity of each product per transaction. Negative values indicate returns/adjustments. |
| `InvoiceDate` | `datetime64[us]` | 0 | 0.00% | Date and time when transaction was generated. |
| `UnitPrice` | `float64` | 0 | 0.00% | Product price per unit in sterling (£). |
| `CustomerID` | `float64` (ID) | 135,080 | 24.93% | 5-digit unique customer ID assigned to registered users. |
| `Country` | `object` (string) | 0 | 0.00% | Name of the country where customer resides (91.4% UK). |

---

## 3. First 5 Raw Data Samples

```
  InvoiceNo StockCode                          Description  Quantity         InvoiceDate  UnitPrice  CustomerID         Country
0    536365    85123A   WHITE HANGING HEART T-LIGHT HOLDER         6 2010-12-01 08:26:00       2.55     17850.0  United Kingdom
1    536365     71053                  WHITE METAL LANTERN         6 2010-12-01 08:26:00       3.39     17850.0  United Kingdom
2    536365    84406B       CREAM CUPID HEARTS COAT HANGER         8 2010-12-01 08:26:00       2.75     17850.0  United Kingdom
3    536365    84029G  KNITTED UNION FLAG HOT WATER BOTTLE         6 2010-12-01 08:26:00       3.39     17850.0  United Kingdom
4    536365    84029E       RED WOOLLY HOTTIE WHITE HEART.         6 2010-12-01 08:26:00       3.39     17850.0  United Kingdom
```

---

## 4. Cancellations, Anomalies & Service Codes Analysis

1. **Cancelled / Returned Invoices (`InvoiceNo` starting with 'C'):**
   - **9,288 rows (1.71%)** belong to cancelled invoices, spanning 3,836 distinct cancellation invoice codes.
   - All cancellation rows have negative quantities (e.g., `Quantity < 0`).
2. **Negative and Zero Quantities:**
   - **10,624 rows (1.96%)** have `Quantity < 0`. This includes formal cancellations ('C' prefix) and inventory write-offs / damaged goods adjustments.
   - 0 rows have `Quantity == 0`.
3. **Prices:**
   - **2 rows** have `UnitPrice < 0` (system adjustments for bad debt).
   - **2,515 rows** have `UnitPrice == 0` (sample items, gifts, unpriced administrative logs).
4. **Service & Non-Product StockCodes:**
   - Identified non-product entries:
     - `POST` (POSTAGE - 1,256 rows)
     - `DOT` (DOTCOM POSTAGE - 710 rows)
     - `M` (Manual - 571 rows)
     - `D` (Discount - 77 rows)
     - `S` (SAMPLES - 63 rows)
     - `AMAZONFEE` (Amazon Fee - 34 rows)
     - `CRUK` (Cancer Research UK Donation - 16 rows)
     - `BANK CHARGES`, `PADS`, `B`

---

## 5. Top 20 Products by Transaction Frequency

| Rank | StockCode | Product Description | Transaction Frequency (Rows) |
| :--- | :--- | :--- | :--- |
| 1 | 85123A | WHITE HANGING HEART T-LIGHT HOLDER | 2,369 |
| 2 | 22423 | REGENCY CAKESTAND 3 TIER | 2,200 |
| 3 | 85099B | JUMBO BAG RED RETROSPOT | 2,159 |
| 4 | 47566 | PARTY BUNTING | 1,727 |
| 5 | 20725 | LUNCH BAG RED RETROSPOT | 1,638 |
| 6 | 84879 | ASSORTED COLOUR BIRD ORNAMENT | 1,501 |
| 7 | 22720 | SET OF 3 CAKE TINS PANTRY DESIGN | 1,473 |
| 8 | 21212 | PACK OF 72 RETROSPOT CAKE CASES | 1,385 |
| 9 | 20727 | LUNCH BAG BLACK SKULL. | 1,350 |
| 10 | 22457 | NATURAL SLATE HEART CHALKBOARD | 1,280 |
| 11 | POST | POSTAGE *(Non-product service code)* | 1,252 |
| 12 | 22386 | JUMBO BAG PINK POLKADOT | 1,251 |
| 13 | 22469 | HEART OF WICKER SMALL | 1,237 |
| 14 | 22960 | JAM MAKING SET WITH JARS | 1,229 |
| 15 | 21931 | JUMBO STORAGE BAG SUKI | 1,214 |
| 16 | 22086 | PAPER CHAIN KIT 50'S CHRISTMAS | 1,210 |
| 17 | 22411 | JUMBO SHOPPER VINTAGE RED PAISLEY | 1,202 |
| 18 | 20728 | LUNCH BAG CARS BLUE | 1,197 |
| 19 | 20733 | LUNCH BAG SPACEBOY DESIGN | 1,192 |
| 20 | 22961 | JAM MAKING SET PRINTED | 1,182 |

---

## 6. Personalization & Category Assessment

### Personalization Feasibility
- **CustomerID Population:** 75.07% of records (406,829 rows) contain valid `CustomerID`s.
- **Unique Registered Customers:** 4,372 distinct customers.
- **Purchase Repeat Rate:**
  - 2,845 customers (65.58%) have made **2 or more purchases** over the 1-year window.
  - Average orders per customer: 4.27 (Max: 209 orders).
- **Conclusion:** `CustomerID` is **sufficiently populated** for personalized market basket recommendations. Unregistered transactions (24.93%) will gracefully fallback to cart-only association and global popularity recommendations.

### Product Category Availability
- **Explicit Category Column:** **None** present in raw data.
- **Categorization Strategy:** A transparent, rule-based text classification approach will be derived from product descriptions (e.g. mapping keywords like `BAG`, `CAKE`, `HEART`, `MUG`, `TEA`, `LIGHT`, `LUNCH BAG`, `BOTTLE`, `CHRISTMAS`, `STORAGE` to standardized product categories). No fake or arbitrary manual categories will be invented.

---

## 7. Feature Mapping Matrix

| Recommendation Pipeline Stage | Usable Dataset Columns | Methodological Role |
| :--- | :--- | :--- |
| **Association Rule Mining (Apriori / FP-Growth)** | `InvoiceNo`, `StockCode`, `Description`, `Quantity` (>0) | One-hot basket matrix encoding ($P(B \mid A)$, Support, Confidence, Lift) |
| **Personalization** | `CustomerID`, `StockCode`, `Quantity`, `InvoiceDate` | Historical purchase frequency, product affinity scores per user |
| **Recency Scoring** | `InvoiceDate`, `CustomerID` | Time decay function ($e^{-\lambda \cdot \Delta t}$) on past purchases |
| **Complementarity & Redundancy** | `Description` (derived categories), `StockCode` | Category cross-coverage & duplicate product filtering |
| **Contextual Signals** | `InvoiceDate` (`Hour`, `DayOfWeek`, `Month`, `Season`) | Contextual weighting (evaluated via ablation study) |
| **Financial / Analytics** | `UnitPrice`, `Quantity`, `Country` | Basket monetary value, regional distribution dashboard |

---

## 8. Recommended Preprocessing Pipeline & Decisions

1. **Service / Non-Product Code Removal:** Filter out non-merchandise stock codes (`POST`, `DOT`, `M`, `D`, `S`, `AMAZONFEE`, `CRUK`, `BANK CHARGES`, `PADS`).
2. **Defensible Cancellation & Return Handling:** 
   - Exclude cancellation transactions (`InvoiceNo` starting with 'C' or `Quantity <= 0`) from association rule mining and positive purchase history training.
   - For net purchase history calculations, pair cancelled quantities with original purchases where applicable.
3. **Data Integrity Cleaning:**
   - Drop rows with missing `Description` (0.27%).
   - Strip leading/trailing whitespaces and standardize uppercase product descriptions.
   - Filter out rows with `UnitPrice <= 0` (2,517 rows).
4. **Product Standardization:** Map 1-to-1 canonical `StockCode` $\rightarrow$ `Description` mapping (resolve minor description variations for identical stock codes).
5. **Data Persistence:** Save clean dataset to `data/processed/cleaned_online_retail.parquet` / `.csv` for reproducibility.
