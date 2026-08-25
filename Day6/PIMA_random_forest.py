from pyexpat import features

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt

# 1. Load the Pima Indians Diabetes Dataset directly from an online source
url = r"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)
features = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age']  # List of feature names
# 2. Split features and target
X = df.drop('outcome', axis=1)
y = df['outcome']

# 3. Stratified train/test split to preserve class proportions
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# 4. Initialize and Train the Random Forest Classifier
# - n_estimators: Number of trees in the forest
# - max_depth: Maximum depth allowed for each individual tree
rf_model = RandomForestClassifier(
    n_estimators=100,      # Build 100 distinct decision trees
    max_depth=5,           # Restrict depth to prevent overfitting
    random_state=42
)
rf_model.fit(X_train, y_train)

# 5. Predict on the test set
y_pred = rf_model.predict(X_test)
y_probs = rf_model.predict_proba(X_test)[:, 1]

# 6. Evaluation Output
print("--- RANDOM FOREST CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))

auc_score = roc_auc_score(y_test, y_probs)
print(f"Random Forest AUC Score: {auc_score:.2f}")

# 7. Visualization of ROC and PR curves
fpr, tpr, _ = roc_curve(y_test, y_probs)
precision, recall, _ = precision_recall_curve(y_test, y_probs)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ROC Plot
ax1.plot(fpr, tpr, label=f'AUC = {auc_score:.2f}', color='darkgreen')
ax1.plot([0, 1], [0, 1], linestyle='--', color='gray')
ax1.set_title('Random Forest ROC Curve')
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.legend()

# PR Plot
ax2.plot(recall, precision, label='PR Curve', color='darkblue')
ax2.set_title('Random Forest Precision-Recall Curve')
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.legend()

plt.tight_layout()
plt.show()

#predict new data allign with the features used in training
new_patient = pd.DataFrame([{
    'preg': 2,
    'glucose': 158,
    'bp': 80,
    'skin': 34,
    'insulin': 150,
    'bmi': 35.2,
    'pedigree': 0.65,
    'age': 45
}])

# 4. Make the Prediction & Tally the Votes
final_prediction = rf_model.predict(new_patient)[0]
# predict_proba returns the fraction of trees that voted for [Class 0, Class 1]
voting_percentages = rf_model.predict_proba(new_patient)[0] 

print("==================================================")
print("            RANDOM FOREST DIAGNOSIS               ")
print("==================================================")
print(f"Votes for 'Not Diabetic' (0): {voting_percentages[0] * 100:.0f} trees")
print(f"Votes for 'Diabetic' (1)    : {voting_percentages[1] * 100:.0f} trees")
print("--------------------------------------------------")
print(f"FINAL PREDICTION: {'Diabetic (1)' if final_prediction == 1 else 'Not Diabetic (0)'}")
print(f"CONFIDENCE      : {max(voting_percentages) * 100:.1f}%")
print("==================================================\n")

# 5. Extract Feature Importance
print("=== AGGREGATED FEATURE IMPORTANCE ===")
importances = rf_model.feature_importances_
feature_ranking = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

# Print the ranked list of how much each feature reduced impurity
for index, row in feature_ranking.iterrows():
    print(f"{row['Feature']:<18}: {row['Importance'] * 100:.1f}%")