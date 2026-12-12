# ============================================================
# KAGGLE DATASET LOADER & END-TO-END FRAUD DETECTION PIPELINE
# ============================================================

import os
import warnings
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import kagglehub
from kagglehub import KaggleDatasetAdapter

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report, precision_recall_curve
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION & DATA LOADING VIA KAGGLEHUB
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
OUTPUT_DIR = "kaggle_fraud_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
TARGET = "Class"

print("Loading full Credit Card Fraud dataset via kagglehub...")
"""df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "mlg-ulb/creditcardfraud",
    "creditcard.csv"
)"""

df= pd.read_csv(r"./data/creditcard.csv")

print(f"Dataset successfully loaded. Shape: {df.shape}")
fraud_rate = df[TARGET].mean()

# ============================================================
# 2. FEATURE ENGINEERING (TEMPORAL & AMOUNT)
# ============================================================
data = df.copy()

# Transform 'Time' into hour of day and cyclic features
if "Time" in data.columns:
    data["transaction_hour"] = (data["Time"] // 3600) % 24
    data["hour_sin"] = np.sin(2 * np.pi * data["transaction_hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["transaction_hour"] / 24)

if "Amount" in data.columns:
    data["amount_log1p"] = np.log1p(data["Amount"])

# Define feature columns (V1-V28, Amount, amount_log1p, transaction_hour, hour_sin, hour_cos)
FEATURES = [col for col in data.columns if col not in [TARGET, "Time"]]

X = data[FEATURES].copy()
y = data[TARGET].copy()

# Chronological split (preserving time order as specified in the project brief)
split_idx = int(len(data) * (1 - TEST_SIZE))
X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]
y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

print(f"Training set rows: {len(X_train):,}, Testing set rows: {len(X_test):,}")

# ============================================================
# 3. PREPROCESSING PIPELINE
# ============================================================
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, FEATURES)
])

# ============================================================
# 4. MODEL TRAINING & COMPARISON (LOGISTIC REGRESSION VS. RANDOM FOREST)
# ============================================================
cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# Logistic Regression Pipeline
logistic_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
])
logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid={"classifier__C": [0.01, 0.1, 1]},
    scoring="average_precision", cv=cv, n_jobs=-1, refit=True
)
logistic_search.fit(X_train, y_train)

# Random Forest Pipeline
rf_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))
])
rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions={
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [10, 20]
    },
    n_iter=2, scoring="average_precision", cv=cv, random_state=RANDOM_STATE, n_jobs=-1, refit=True
)
rf_search.fit(X_train, y_train)

# Select best model based on cross-validation PR-AUC
if logistic_search.best_score_ >= rf_search.best_score_:
    best_model = logistic_search.best_estimator_
    best_model_name = "Tuned Logistic Regression"
else:
    best_model = rf_search.best_estimator_
    best_model_name = "Tuned Random Forest"

print(f"\nSelected Best Model: {best_model_name}")

# ============================================================
# 5. THRESHOLD TUNING & EVALUATION
# ============================================================
best_probs = best_model.predict_proba(X_test)[:, 1]

# Tune decision threshold to maximize F1-score
thresholds = np.arange(0.05, 0.96, 0.05)
thresh_results = pd.DataFrame([
    {
        "threshold": t,
        "f1": f1_score(y_test, (best_probs >= t).astype(int), zero_division=0),
        "precision": precision_score(y_test, (best_probs >= t).astype(int), zero_division=0),
        "recall": recall_score(y_test, (best_probs >= t).astype(int), zero_division=0)
    } for t in thresholds
])
best_threshold = thresh_results.loc[thresh_results["f1"].idxmax(), "threshold"]
optimized_preds = (best_probs >= best_threshold).astype(int)

final_metrics = {
    "Accuracy": accuracy_score(y_test, optimized_preds),
    "Balanced Accuracy": balanced_accuracy_score(y_test, optimized_preds),
    "Precision": precision_score(y_test, optimized_preds, zero_division=0),
    "Recall": recall_score(y_test, optimized_preds, zero_division=0),
    "F1": f1_score(y_test, optimized_preds, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, best_probs),
    "PR-AUC": average_precision_score(y_test, best_probs)
}

print("\nFinal Classification Report:")
print(classification_report(y_test, optimized_preds, digits=4))

# ============================================================
# 6. GENERATE & SAVE VISUALIZATIONS
# ============================================================
print("Generating visualizations...")

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, best_probs)
plt.figure(figsize=(7, 5))
plt.plot(recall, precision, label=f"PR-AUC = {final_metrics['PR-AUC']:.4f}", color="#2ca02c", lw=2)
plt.axhline(fraud_rate, linestyle="--", label=f"Fraud Prevalence = {fraud_rate:.4f}", color="gray")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Precision-Recall Curve — {best_model_name}")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "precision_recall_curve.png"), dpi=200)
plt.close()

# Confusion Matrix
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, optimized_preds)
plt.imshow(cm, cmap="Blues", aspect="auto")
plt.colorbar()
plt.xticks([0, 1], ["Predicted Legitimate", "Predicted Fraud"])
plt.yticks([0, 1], ["Actual Legitimate", "Actual Fraud"])
plt.title(f"Confusion Matrix (Threshold = {best_threshold:.2f})")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="black" if cm[i, j] < cm.max()/2 else "white")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=200)
plt.close()

# Save artifacts
joblib.dump(best_model, os.path.join(OUTPUT_DIR, "credit_fraud_model.joblib"))
print(f"\nPipeline complete! Artifacts saved to '{OUTPUT_DIR}/'.")