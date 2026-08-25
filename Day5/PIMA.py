import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# 1. Load the Pima Indians Diabetes Dataset directly from an online source
url = r"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# 2. Split features and target (Outcome: 1 = Diabetic, 0 = Healthy)
X = df.drop('outcome', axis=1)
y = df['outcome']

# 3. Stratified split to maintain class balance in train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# 4. Scale features (Logistic Regression converges better with scaled data)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train the model
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# 6. Predict on the test set
y_pred = model.predict(X_test_scaled)

# 7. Extract raw Confusion Matrix components
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("--- DIABETES MODEL EVALUATION OUTPUT ---")
print(f"True Negatives  (Healthy correctly identified): {tn}")
print(f"False Positives (Healthy misclassified as Diabetic): {fp}")
print(f"False Negatives (Diabetic missed by model): {fn}")
print(f"True Positives  (Diabetic correctly identified): {tp}")

# 8. Calculate and display metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")

# 9. ROC Curve and AUC
y_probs = model.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
auc_score = roc_auc_score(y_test, y_probs)
#detail matrics
print("\n Detailed Metrics:")
print(classification_report(y_test, y_pred))
plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, label=f'AUC = {auc_score:.2f}')
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()

