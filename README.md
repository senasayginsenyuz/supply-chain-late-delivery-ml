# Late Delivery Risk Prediction — Supply Chain Analytics

*A machine learning project combining production planning domain expertise with data science to predict which orders will be delivered late.*

---

## Business Problem

In supply chain management, late deliveries disrupt production schedules, erode customer trust, and drive up operational costs. The question this project answers: **can we flag at-risk orders before they ship, so planners can take proactive action?**

If a model can reliably identify high-risk orders at the time of placement, a supply chain team can:
- Expedite shipping for flagged orders
- Notify customers ahead of time
- Reallocate resources before delays become crises

**Target variable:** `Late_delivery_risk` — 1 if an order is delivered late, 0 if on time.

---

## Dataset

**Source:** [DataCo Smart Supply Chain for Big Data Analysis](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis) (Kaggle)

| Property | Value |
|---|---|
| Rows | 180,519 |
| Original features | 53 |
| Final features used | 25 |
| Class distribution | 54.8% late / 45.2% on time |

**Notable data quality observation:** The raw dataset contained a `Customer Password` column — a real-world reminder that production data frequently includes sensitive fields that must be identified and excluded before any modeling work begins.

---

## Data Preprocessing

**Leakage removal (critical):** Three columns were excluded because they are only known *after* delivery:
- `Delivery Status` — directly encodes the outcome (e.g. "Late delivery")
- `Days for shipping (real)` — determines lateness; not available at order time
- `shipping date (DateOrders)` — only known after dispatch

**Identifier removal:** Order IDs, Customer IDs and similar keys carry no predictive signal.

**Missing value handling:**
- `Product Description`: 100% missing → dropped
- `Order Zipcode`: 86% missing → dropped

**Feature engineering:**
- Extracted `order_month`, `order_day_of_week`, `order_year` from order date
- Dropped high-cardinality geographic columns in favour of region/country aggregates
- Label encoded 10 categorical features

---

## Methodology

Four models were built and compared on an 80/20 stratified train/test split:

| Model | Description |
|---|---|
| Baseline | Predicts every order as late — the performance floor all models must beat |
| Logistic Regression | Linear classifier with L2 regularisation (C=1). Features scaled with StandardScaler fitted on train only |
| XGBoost (default) | 100 gradient-boosted trees with default hyperparameters |
| **XGBoost (tuned)** | 200 trees, reduced depth and regularisation parameters to eliminate overfitting |

---

## Results

| Model | F1 On Time | F1 Late | Weighted F1 | Accuracy | Train Acc | Test Acc | Overfit |
|---|---|---|---|---|---|---|---|
| Baseline | 0.00 | 0.71 | 0.39 | 0.55 | — | — | None |
| Logistic Regression | 0.71 | 0.67 | 0.69 | 0.69 | 0.688 | 0.690 | ~0% ✓ |
| XGBoost (default) | 0.73 | 0.70 | 0.71 | 0.72 | 0.742 | 0.716 | 2.6% ⚠️ |
| **XGBoost (tuned)** | **0.74** | **0.68** | **0.71** | **0.71** | **0.713** | **0.714** | **~0% ✓** |

**Selected model: XGBoost (tuned) at default threshold (0.50).** Weighted F1 improved from 0.39 (baseline) to 0.71 — an 82% relative improvement, with virtually zero overfitting.

---

## Threshold Analysis

The model outputs a probability for each order. The default decision threshold is 0.50 — orders above this probability are classified as late. Lowering the threshold increases recall (more late orders caught) at the cost of precision (more false alarms).

| Threshold | Precision (Late) | Recall (Late) | F1 (Late) | Weighted F1 | Accuracy |
|---|---|---|---|---|---|
| 0.35 | 0.574 | 0.998 | 0.729 | — | 0.593 |
| 0.40 | 0.664 | 0.780 | 0.717 | 0.66 | 0.663 |
| **0.50 (selected)** | **0.874** | **0.560** | **0.682** | **0.71** | **0.714** |
| 0.55 | 0.887 | 0.544 | 0.675 | — | 0.712 |

**Why 0.50 was chosen:** Threshold 0.40 improves recall for late orders (0.56 → 0.78) but reduces the on-time recall significantly (0.90 → 0.52), and drops the weighted F1 from 0.71 to 0.66. Lowering the threshold is a trade-off, not a genuine model improvement — it compensates for model weakness rather than addressing it. The preferred path is to improve the model itself so that high recall and high precision are achieved simultaneously at the default threshold.

**Note on threshold 0.35:** At this level the model flags 95% of all orders as late, making it operationally identical to the baseline. The recall gain is meaningless without selectivity.

---

## Key Insight: What Drives Late Delivery?

Feature importance analysis reveals two features account for the vast majority of predictive power:

1. **Shipping Mode** (~45% of importance) — how an order ships is the single strongest predictor of late delivery risk.
2. **Days for shipment (scheduled)** (~38%) — the planned delivery window is almost as predictive as the shipping method.

All other features (region, date components, market, order type) contribute minimally. This aligns with supply chain intuition: *delivery risk is primarily a function of how quickly you are trying to ship and how much buffer is scheduled.*

---

## The Data Ceiling: A Domain-Driven Finding

The model's recall for late orders plateaus at ~56%. Rather than assuming this was a modeling problem, I tested whether it was a **data** problem:

1. **Hyperparameter tuning** — eliminated overfitting but left weighted F1 unchanged at 0.71.
2. **Feature engineering** — added geographic coordinates (a proxy for shipping distance), seasonality flags, and order-value features. Performance was **identical** — the model ignored them because they carried no additional signal.

Both experiments hit the same wall, confirming the limitation lies in the **data**, not the model. From a production planning perspective, the true drivers of late delivery — weather, traffic, carrier reliability, real shipping distance — are simply absent from this dataset. No amount of tuning or feature engineering can recover signal that was never collected.

**This is the project's core conclusion:** improving recall requires *richer data*, not a better algorithm. Identifying which data is missing is itself a domain-informed result.

---

## Limitations and Future Work

- **Recall gap:** The model recalls 56% of actual late orders at the default threshold. The path to improvement lies in better feature engineering and model development — not threshold manipulation.
- **Feature engineering opportunities:** Supplier reliability history, product category risk scores, and order complexity metrics could meaningfully improve recall.
- **Cross-validation:** A single train/test split was used; k-fold cross-validation would produce more robust estimates.
- **Part 2 — Regression:** Predicting the actual number of delivery days using Linear Regression and XGBoost Regressor, complementing this classification pipeline.

---

## Tech Stack

Python · Pandas · Scikit-learn · XGBoost · Matplotlib · Seaborn

---

## Author

**Sena Saygın Şenyüz**  
Industrial Engineer & Data Analyst | ECBA® Certified  
Production planning background applied to supply chain analytics.

[LinkedIn](https://linkedin.com/in/senasayginsenyuz/)
