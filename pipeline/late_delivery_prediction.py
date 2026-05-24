"""
Late Delivery Risk Prediction - Supply Chain Analytics
=======================================================
Predicts whether an order will be delivered late using the DataCo
Smart Supply Chain dataset.

Dataset: https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
Download DataCoSupplyChainDataset.csv and place it in the same folder before running.

Author: Sena Saygin Senyuz
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             precision_score, recall_score, f1_score)
from xgboost import XGBClassifier
import matplotlib.pyplot as plt


# ============================================================
# 1. LOAD DATA
# ============================================================
# Note: the file is encoded in latin-1, not utf-8
df = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin-1')
print("Dataset shape:", df.shape)
print("\nTarget distribution:")
print(df['Late_delivery_risk'].value_counts())


# ============================================================
# 2. FEATURE SELECTION (remove leakage, IDs, useless columns)
# ============================================================
y = df['Late_delivery_risk']

cols_to_drop = [
    'Late_delivery_risk',                                  # target
    'Delivery Status', 'Days for shipping (real)',         # leakage
    'shipping date (DateOrders)',                          # leakage
    'Product Description', 'Order Zipcode',                # mostly missing
    'Order Id', 'Customer Id', 'Order Customer Id',        # identifiers
    'Order Item Id', 'Product Card Id', 'Order Item Cardprod Id',
    'Customer Email', 'Customer Fname', 'Customer Lname',   # personal data
    'Customer Password', 'Customer Street', 'Product Image',
    'Product Status',
    'Category Id', 'Department Id', 'Product Category Id',  # redundant
    'Latitude', 'Longitude',                               # coordinates
    'Product Name',
]
X = df.drop(columns=cols_to_drop)


# ============================================================
# 3. FEATURE ENGINEERING & ENCODING
# ============================================================
# Extract numeric features from the order date
X['order date (DateOrders)'] = pd.to_datetime(X['order date (DateOrders)'])
X['order_month'] = X['order date (DateOrders)'].dt.month
X['order_day_of_week'] = X['order date (DateOrders)'].dt.dayofweek
X['order_year'] = X['order date (DateOrders)'].dt.year
X = X.drop(columns=['order date (DateOrders)'])

# Drop high-cardinality geographic columns (region/country are enough)
X = X.drop(columns=['Customer City', 'Customer State', 'Customer Zipcode',
                    'Order City', 'Order State'])

# Label encode remaining categorical columns
categorical_cols = X.select_dtypes(include='object').columns.tolist()
le = LabelEncoder()
for col in categorical_cols:
    X[col] = le.fit_transform(X[col].astype(str))

print("\nFinal feature set:", X.shape)


# ============================================================
# 4. TRAIN / TEST SPLIT (80/20, stratified)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


# ============================================================
# 5. BASELINE (majority class) - the floor every model must beat
# ============================================================
baseline = DummyClassifier(strategy='most_frequent', random_state=42)
baseline.fit(X_train, y_train)
print("\n=== BASELINE ===")
print(classification_report(y_test, baseline.predict(X_test),
      target_names=['On time (0)', 'Late (1)'], zero_division=0))


# ============================================================
# 6. LOGISTIC REGRESSION (scaled + L2 regularization)
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train only
X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_scaled, y_train)
print("\n=== LOGISTIC REGRESSION ===")
print(classification_report(y_test, lr.predict(X_test_scaled),
      target_names=['On time (0)', 'Late (1)'], zero_division=0))


# ============================================================
# 7. XGBOOST (default)
# ============================================================
xgb = XGBClassifier(n_estimators=100, random_state=42)
xgb.fit(X_train, y_train)
print("\n=== XGBOOST (default) ===")
print(classification_report(y_test, xgb.predict(X_test),
      target_names=['On time (0)', 'Late (1)'], zero_division=0))


# ============================================================
# 8. XGBOOST (tuned) - eliminates mild overfitting
# ============================================================
xgb_tuned = XGBClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=4,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
    random_state=42)
xgb_tuned.fit(X_train, y_train)
y_pred_tuned = xgb_tuned.predict(X_test)
print("\n=== XGBOOST (tuned) - SELECTED MODEL ===")
print(classification_report(y_test, y_pred_tuned,
      target_names=['On time (0)', 'Late (1)'], zero_division=0))
print("Train accuracy:", round(accuracy_score(y_train, xgb_tuned.predict(X_train)), 3))
print("Test accuracy: ", round(accuracy_score(y_test, y_pred_tuned), 3))


# ============================================================
# 9. THRESHOLD ANALYSIS (precision/recall trade-off)
# ============================================================
y_proba = xgb_tuned.predict_proba(X_test)[:, 1]
print("\n=== THRESHOLD ANALYSIS ===")
print(f"{'Threshold':<10} {'Precision':<12} {'Recall':<10} {'F1'}")
for t in np.arange(0.30, 0.65, 0.05):
    pred_t = (y_proba >= t).astype(int)
    print(f"{t:<10.2f} "
          f"{precision_score(y_test, pred_t, zero_division=0):<12.3f} "
          f"{recall_score(y_test, pred_t, zero_division=0):<10.3f} "
          f"{f1_score(y_test, pred_t, zero_division=0):.3f}")


# ============================================================
# 10. FEATURE IMPORTANCE
# ============================================================
feat_imp = pd.Series(xgb_tuned.feature_importances_, index=X_train.columns)
feat_imp.sort_values(ascending=False).head(10).plot(kind='bar', figsize=(10, 4))
plt.title('Top 10 Feature Importances (XGBoost)')
plt.ylabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=120, bbox_inches='tight')
plt.show()
# Result: 'Shipping Mode' (~0.45) and 'Days for shipment (scheduled)' (~0.38)
# dominate; all other features are near zero.


# ============================================================
# 11. FEATURE ENGINEERING EXPERIMENT (testing the data ceiling)
# ============================================================
# Question: Is the ~56% recall a MODEL limitation or a DATA limitation?
# Test: engineer domain-informed features (incl. geographic coordinates as a
# proxy for shipping distance) and check whether performance improves.
X_fe = X.copy()
X_fe['Latitude'] = df['Latitude']          # geographic proxy for "distance"
X_fe['Longitude'] = df['Longitude']
X_fe['is_peak_season'] = X_fe['order_month'].isin([11, 12]).astype(int)
X_fe['is_weekend_order'] = (X_fe['order_day_of_week'] >= 5).astype(int)
X_fe['unit_price'] = X_fe['Order Item Total'] / X_fe['Order Item Quantity'].replace(0, 1)

X_train_fe, X_test_fe, y_train, y_test = train_test_split(
    X_fe, y, test_size=0.2, random_state=42, stratify=y)

xgb_fe = XGBClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=4,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
    random_state=42)
xgb_fe.fit(X_train_fe, y_train)
print("\n=== XGBOOST + FEATURE ENGINEERING ===")
print(classification_report(y_test, xgb_fe.predict(X_test_fe),
      target_names=['On time (0)', 'Late (1)'], zero_division=0))

# FINDING: results are identical to Section 8 -> confirms the DATA CEILING.
# The model ignores the new features because they carry no extra signal.
# The true drivers of late delivery (weather, traffic, carrier performance,
# real distance) are ABSENT from this dataset; no engineered feature derived
# from the existing columns can recover them. Improving recall requires
# external data, not further modeling.
