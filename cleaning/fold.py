import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb  # Using LightGBM as a standard high-performance example

# =====================================================================
# 1. SETUP SAMPLE DATA & CONFIGURATION
# =====================================================================
# Simulating a medical/tabular dataset with 12 rows, 4 unique patients
df = pd.DataFrame({
    "feature_1":  [1.2, 1.5, 1.1, 5.1, 5.5, 4.9, 9.1, 8.8, 9.3, 2.1, 2.3, 2.5],
    "feature_2":  [0.4, 0.5, 0.3, 1.8, 1.9, 1.7, 3.2, 3.1, 3.4, 0.8, 0.9, 0.7],
    "label": [0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0],  # Imbalanced
    "patient_id":  ["P1", "P1", "P1", "P2", "P2", "P2", "P3", "P3", "P3", "P4", "P4", "P4"]
})

features = ["feature_1", "feature_2"]
X = df[features].values
y = df["label"].values
groups = df["patient_id"].values

# Configure Cross-Validation
N_SPLITS = 4
sgkf = StratifiedGroupKFold(n_splits=N_SPLITS)

# Initialize arrays to capture global out-of-fold (OOF) predictions and evaluation metrics
oof_predictions = np.zeros(len(df))
fold_metrics = []

print("🚀 Starting Elongated Stratified Group K-Fold Pipeline...\n")

# =====================================================================
# 2. CROSS-VALIDATION LOOP
# =====================================================================
for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
    
    # Slice the original dataframe to perform patient overlap validation
    train_data = df.iloc[train_idx]
    val_data = df.iloc[val_idx]
    
    # 🛑 YOUR VERIFICATION STEP (Ensures Zero Leakage)
    train_patients = set(train_data["patient_id"])
    val_patients = set(val_data["patient_id"])
    assert len(train_patients.intersection(val_patients)) == 0, f"Leakage detected in Fold {fold}!"
    
    # Extract training and validation arrays using the indices
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    
    # Edge case logger for target distribution safety
    val_positives = y_val.sum()
    if val_positives == 0:
        print(f"⚠️ Fold {fold}: 0 positive samples found in validation subset.")
        
    print(
        f"Fold {fold}: Train patients={len(train_patients)}, "
        f"Val patients={len(val_patients)}, Val positives={val_positives}"
    )
    
    # 🧠 MODEL TRAINING & INFERENCE
    # Initialize a baseline classifier
    model = lgb.LGBMClassifier(n_estimators=50, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    
    # Predict probabilities for the validation set ([:, 1] grabs class 1 probabilities)
    val_preds = model.predict_proba(X_val)[:, 1]
    
    # Map the localized fold predictions back to the global Out-Of-Fold array using validation indices
    oof_predictions[val_idx] = val_preds
    
    # Calculate and store localized performance metric (e.g., accuracy)
    fold_accuracy = model.score(X_val, y_val)
    fold_metrics.append(fold_accuracy)

# =====================================================================
# 3. GLOBAL METRIC EVALUATION
# =====================================================================
print("\n" + "="*50)
print("📊 FINAL PIPELINE REPORT")
print("="*50)
for f, acc in enumerate(fold_metrics):
    print(f"Fold {f} Accuracy: {acc:.4f}")

mean_oof_acc = np.mean(fold_metrics)
print(f"\nMean CV Accuracy: {mean_oof_acc:.4f}")

# Append the final out-of-fold probability distributions back to the original dataframe for analysis
df["oof_pred_probability"] = oof_predictions
