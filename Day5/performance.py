import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_curve, roc_auc_score, precision_recall_curve
import matplotlib.pyplot as plt

# 1. Load the Pima dataset (handling missing values by replacing 0 with NaN/median)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['pregnancies', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=columns)

# Preprocessing: Fill zeros in relevant columns with median
cols_to_clean = ['glucose', 'bp', 'skin', 'insulin', 'bmi']
for col in cols_to_clean:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# 2. Define Features and Target
X = df.drop('outcome', axis=1)
y = df['outcome']

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Predictions and Probabilities
y_pred = model.predict(X_test)
y_probs = model.predict_proba(X_test)[:, 1]

# 6. Output Classification Report (Macro vs Weighted)
print("--- CLASSIFICATION REPORT (Macro vs Weighted Averaging) ---")
print(classification_report(y_test, y_pred))

# 7. Visualization: ROC and PR Curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ROC
fpr, tpr, _ = roc_curve(y_test, y_probs)
auc = roc_auc_score(y_test, y_probs)
ax1.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
ax1.plot([0, 1], [0, 1], linestyle='--')
ax1.set_title('ROC Curve')
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.legend()

# PR
precision, recall, _ = precision_recall_curve(y_test, y_probs)
ax2.plot(recall, precision, label='PR Curve')
ax2.set_title('Precision-Recall Curve')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.legend()

plt.tight_layout()
plt.show()