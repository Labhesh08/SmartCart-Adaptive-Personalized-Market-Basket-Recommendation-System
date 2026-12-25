# Environment Setup & Reproducibility Guide

This guide provides step-by-step instructions for installing and running **SmartCart: ML-Based Market Basket Analysis** in a fresh Python environment.

---

## 1. Prerequisites

- **Python**: Version 3.9, 3.10, 3.11, 3.12, 3.13, or 3.14.
- **Git**: Installed and available on system path.
- **Raw Dataset**: Place `Online Retail.xlsx` in the `data/raw/` directory.

---

## 2. Fresh Installation Walkthrough

### Step 1: Clone Repository & Navigate to Workspace
```bash
cd "c:\Users\athar\Desktop\ML CP"
```

### Step 2: Create Virtual Environment
- **Windows**:
  ```cmd
  python -m venv .venv
  .venv\Scripts\activate
  ```
- **macOS / Linux**:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```
*(Or use `pip install -r requirements-lock.txt` for strict version pinning)*

---

## 3. Verifying System Health

To run automated checks verifying directory structure, dataset integrity, model artifacts, database state, and running all unit tests:

```bash
python scripts/verify_project.py
```

Expected Output:
```
=========================================================================
 SYSTEM HEALTH CHECK PASSED! Project is 100% ready for demonstration.
=========================================================================
```

---

## 4. Running the Web Application

To start the interactive web application in one command:

```bash
python run_demo.py
```

Then open your browser and navigate to:
**`http://127.0.0.1:5000`**

---

## 5. Running Research ML Pipelines (Phases 2–8)

If you wish to re-execute the offline data engineering, association mining, or ablation study pipelines:

```bash
# 1. Preprocessing Pipeline
python -m src.preprocessing.pipeline

# 2. EDA Pipeline
python -m src.eda.run_eda

# 3. Association Rule Mining
python -m src.association.pipeline_association

# 4. Standard MBA Baseline Evaluation
python -m src.recommendation.pipeline_recommendation

# 5. Adaptive Personalized Model Evaluation
python -m src.recommendation.pipeline_adaptive

# 6. Controlled Ablation & Statistical Validation Study
python -m src.recommendation.pipeline_ablation
```

---

## 6. Running Automated Tests

```bash
pytest tests/
```
All 51 unit, safety, database, and API integration tests will run and report 100% pass status.
