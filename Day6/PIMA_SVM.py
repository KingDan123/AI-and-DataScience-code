import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt

# 1. Load the Pima Indians Diabetes Dataset
url = r"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# 2. Split features and target
X = df.drop('outcome', axis=1)
y = df['outcome']

# 3. Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# 4. Feature Scaling (CRITICAL for SVM because it relies on distance calculations)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Initialize and Train the Support Vector Classifier
# - kernel='rbf': Handles non-linear patterns using the Radial Basis Function
# - C=1.0: Regularization parameter balancing margin maximization and error penalty
# - probability=True: Enables probability output for ROC/PR curves
svm_model = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
svm_model.fit(X_train_scaled, y_train)

# 6. Predict on the test set
y_pred = svm_model.predict(X_test_scaled)
y_probs = svm_model.predict_proba(X_test_scaled)[:, 1]

# 7. Evaluation Output
print("--- SUPPORT VECTOR MACHINE CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))

auc_score = roc_auc_score(y_test, y_probs)
print(f"SVM AUC Score: {auc_score:.2f}")

# 8. Visualization of ROC and PR curves
fpr, tpr, _ = roc_curve(y_test, y_probs)
precision, recall, _ = precision_recall_curve(y_test, y_probs)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ROC Plot
ax1.plot(fpr, tpr, label=f'AUC = {auc_score:.2f}', color='purple')
ax1.plot([0, 1], [0, 1], linestyle='--', color='gray')
ax1.set_title('SVM ROC Curve')
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.legend()

# PR Plot
ax2.plot(recall, precision, label='PR Curve', color='teal')
ax2.set_title('SVM Precision-Recall Curve')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.legend()

plt.tight_layout()
plt.show()