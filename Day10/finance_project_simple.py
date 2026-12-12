# ============================================================
# STREAMLINED CREDIT CARD FRAUD DETECTION PIPELINE
# ============================================================

import os
import warnings
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION & SETUP
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
DATA_PATH = r"./data/credit_card_fraud_10k.csv"
OUTPUT_DIR = "fraud_ml_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
TARGET = "is_fraud"

# ============================================================
# 2. DATA LOADING & FEATURE ENGINEERING
# ============================================================
print("Loading and preprocessing dataset...")
df = pd.read_csv(DATA_PATH)
fraud_rate = df[TARGET].mean()

data = df.copy()

# Feature Engineering
if "amount" in data.columns:
    data["amount_log1p"] = np.log1p(data["amount"])
if "transaction_hour" in data.columns:
    data["hour_sin"] = np.sin(2 * np.pi * data["transaction_hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["transaction_hour"] / 24)
if "foreign_transaction" in data.columns and "location_mismatch" in data.columns:
    data["risk_flags"] = data["foreign_transaction"] + data["location_mismatch"]
if "amount_log1p" in data.columns and "velocity_last_24h" in data.columns:
    data["amount_x_velocity"] = data["amount_log1p"] * (1 + data["velocity_last_24h"])

FEATURES = [
    "amount", "amount_log1p", "transaction_hour", "hour_sin", "hour_cos",
    "merchant_category", "foreign_transaction", "location_mismatch",
    "risk_flags", "device_trust_score", "velocity_last_24h",
    "amount_x_velocity", "cardholder_age"
]
FEATURES = [col for col in FEATURES if col in data.columns]

X = data[FEATURES].copy()
y = data[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

# ============================================================
# 3. PREPROCESSING PIPELINE
# ============================================================
numeric_features = [col for col in FEATURES if col != "merchant_category"]
categorical_features = ["merchant_category"] if "merchant_category" in FEATURES else []

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ============================================================
# 4. MODEL TRAINING & TUNING (CV & GRID SEARCH)
# ============================================================
cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# Logistic Regression Search
logistic_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
])
logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid={"classifier__C": [0.01, 0.1, 1, 10, 100]},
    scoring="average_precision", cv=cv, n_jobs=-1, refit=True
)
logistic_search.fit(X_train, y_train)

# Random Forest Search
rf_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))
])
rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions={
        "classifier__n_estimators": [100, 300, 400],
        "classifier__max_depth": [None, 8, 16],
        "classifier__min_samples_leaf": [1, 3, 5]
    },
    n_iter=6, scoring="average_precision", cv=cv, random_state=RANDOM_STATE, n_jobs=-1, refit=True
)
rf_search.fit(X_train, y_train)

# Select Best Model based on Validation Score
best_model = logistic_search.best_estimator_ if logistic_search.best_score_ >= rf_search.best_score_ else rf_search.best_estimator_
best_model_name = "Tuned Logistic Regression" if logistic_search.best_score_ >= rf_search.best_score_ else "Tuned Random Forest"
print(f"\nBest Model Selected: {best_model_name}")

# ============================================================
# 5. EVALUATION & VISUALIZATION UTILITIES
# ============================================================
def evaluate_preds(y_true, preds, probs):
    return {
        "Accuracy": accuracy_score(y_true, preds),
        "Balanced Accuracy": balanced_accuracy_score(y_true, preds),
        "Precision": precision_score(y_true, preds, zero_division=0),
        "Recall": recall_score(y_true, preds, zero_division=0),
        "F1": f1_score(y_true, preds, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probs),
        "PR-AUC": average_precision_score(y_true, probs)
    }

best_preds = best_model.predict(X_test)
best_probs = best_model.predict_proba(X_test)[:, 1]
final_metrics = evaluate_preds(y_test, best_preds, best_probs)

# Threshold Optimization using F1-score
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

# ============================================================
# 6. GENERATE & SAVE VISUALIZATIONS
# ============================================================
print("Generating and saving visualizations...")

# 1. Class Distribution Plot
plt.figure(figsize=(7, 5))
target_counts = df[TARGET].value_counts().sort_index()
bars = plt.bar(["Legitimate", "Fraud"], [target_counts.get(0, 0), target_counts.get(1, 0)], color=['#4C72B0', '#C44E52'])
plt.title("Class Distribution")
plt.ylabel("Number of Transactions")
for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{int(bar.get_height()):,}", ha="center", va="bottom")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_class_distribution.png"), dpi=200)
plt.close()

# 2. Confusion Matrix Plot
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, optimized_preds)
plt.imshow(cm, cmap="Blues", aspect="auto")
plt.colorbar()
plt.xticks([0, 1], ["Predicted Legitimate", "Predicted Fraud"])
plt.yticks([0, 1], ["Actual Legitimate", "Actual Fraud"])
plt.title(f"Confusion Matrix — {best_model_name}")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="black" if cm[i, j] < cm.max()/2 else "white")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_confusion_matrix.png"), dpi=200)
plt.close()

# 3. Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, best_probs)
plt.figure(figsize=(7, 5))
plt.plot(recall, precision, label=f"PR-AUC = {final_metrics['PR-AUC']:.4f}", color="#2ca02c")
plt.axhline(fraud_rate, linestyle="--", label=f"Fraud Prevalence = {fraud_rate:.4f}", color="gray")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_precision_recall_curve.png"), dpi=200)
plt.close()

# 4. Final Metrics Bar Chart
plt.figure(figsize=(9, 5))
metrics_df = pd.DataFrame(list(final_metrics.items()), columns=["metric", "score"])
bars = plt.bar(metrics_df["metric"], metrics_df["score"], color="#1f77b4")
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Final Model Performance Metrics")
plt.xticks(rotation=20, ha="right")
for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015, f"{bar.get_height():.3f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_final_metrics.png"), dpi=200)
plt.close()

# ============================================================
# 7. SERIALIZATION & ARTIFACT EXPORT
# ============================================================
joblib.dump(best_model, os.path.join(OUTPUT_DIR, "final_fraud_classifier.joblib"))

metadata = {
    "model": best_model_name,
    "features": FEATURES,
    "decision_threshold": float(best_threshold),
    "metrics": final_metrics
}
with open(os.path.join(OUTPUT_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print(f"\nPipeline successfully completed! All artifacts and visualizations saved to '{OUTPUT_DIR}/'.")