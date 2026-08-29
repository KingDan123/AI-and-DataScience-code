import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. Data Loading & Preparation
# ==========================================
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target  # 0 = malignant, 1 = benign (Note: let's invert or map so 1 = Malignant for clinical clarity)
# In sklearn, target: 0 = malignant, 1 = benign. Let's remap: 1 = Malignant, 0 = Benign
y_malignant = np.where(y == 0, 1, 0)

print(f"Dataset Shape: {X.shape}")
print(f"Class Distribution (Malignant=1, Benign=0): \n{pd.Series(y_malignant).value_counts()}")

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y_malignant, test_size=0.2, random_state=42, stratify=y_malignant
)

# ==========================================
# 2. Feature Scaling & Model Training
# ==========================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train a Random Forest Classifier
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train_scaled, y_train)

# ==========================================
# 3. Clinical-Metric Evaluation & Special Requirement
# ==========================================
y_pred = rf_clf.predict(X_test_scaled)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n--- Confusion Matrix ---")
print(cm)
# cm layout: [[TN, FP], [FN, TP]]
tn, fp, fn, tp = cm.ravel()

print("\n--- Clinical Metrics Interpretation (Positive Class = Malignant) ---")
print(f"True Positives (TP): {tp}")
print(f"False Negatives (FN): {fn}")
print(f"False Positives (FP): {fp}")

# Special Requirement: Explicitly state what a False Negative means clinically
print("\n[Clinical Definition of False Negative]:")
print(f"-> {fn} patient(s) with malignant tumors were incorrectly classified as benign.")
print("   Clinical Impact: Delayed medical intervention, progression of cancer, and severe patient risk.")

# Detailed classification report focusing on the positive class
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# ==========================================
# 4. Extension Task: Feature Importance Analysis
# ==========================================
importances = rf_clf.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': data.feature_names,
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\n--- Top 5 Most Important Features for Tumor Characterization ---")
print(feature_importance_df.head(5))