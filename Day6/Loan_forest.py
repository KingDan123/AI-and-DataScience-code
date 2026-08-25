import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# 1. Load the Loan Approval Dataset
df = pd.read_csv(r'.\data\loan_data.csv')  

# 2. Separate Features (X) and Target (y)
# Drop non-numeric identifier columns & target/leakage columns
columns_to_drop = ['loan_decision']

if 'applicant_id' in df.columns:
    columns_to_drop.append('applicant_id')

if 'default_risk_probability' in df.columns:
    columns_to_drop.append('default_risk_probability')

X = df.drop(columns=columns_to_drop)

# Convert string target ('Approve'/'Reject') to binary numeric values (0 and 1)
# 1 = Reject (Positive Class), 0 = Approve (Negative Class)
y = df['loan_decision'].apply(lambda x: 1 if x == 'Reject' or x == 1 else 0)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train Random Forest Classifier
rf_loan_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,            # Prevents individual trees from overfitting
    class_weight='balanced', # Crucial if loan rejections are rarer than approvals
    random_state=42
)
rf_loan_model.fit(X_train, y_train)

# 5. Evaluate Model Performance
y_preds = rf_loan_model.predict(X_test)
y_probs = rf_loan_model.predict_proba(X_test)[:, 1]

print("=== LOAN APPROVAL MODEL PERFORMANCE ===")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_probs):.3f}\n")
print(classification_report(y_test, y_preds, target_names=['Approve (0)', 'Reject (1)']))

# 6. Extract Feature Importance for Risk & Compliance Team
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance_Weight': rf_loan_model.feature_importances_
}).sort_values(by='Importance_Weight', ascending=False)

importance_df['Percentage'] = (importance_df['Importance_Weight'] * 100).round(2).astype(str) + '%'

print("=== REGULATORY EXPLAINABILITY: FEATURE IMPORTANCE ===")
print(importance_df[['Feature', 'Percentage']].to_string(index=False))

# 7. Predict Loan Decision for a New Applicant(applicant_id	credit_score	income	employment_history_years	existing_debt	loan_amount_requested	repayment_history_score	debt_to_income_ratio	default_risk_probability	loan_decision)
new_applicant = pd.DataFrame([{
    'credit_score': 720,
    'income': 85000,
    'employment_history_years': 5,
    'existing_debt': 15000,
    'loan_amount_requested': 25000,
    'repayment_history_score': 0.85,
    'debt_to_income_ratio': 0.18
}])
new_prediction = rf_loan_model.predict(new_applicant)
print(f"Predicted Loan Decision for New Applicant: {new_prediction[0]}")
print(f"Predicted Class: {'Reject' if new_prediction[0] == 1 else 'Approve'}")
#plot feature importance
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.barh(importance_df['Feature'], importance_df['Importance_Weight'])
plt.xlabel('Feature Importance')
plt.title('Random Forest: Feature Importance for Loan Approval')
plt.gca().invert_yaxis()
plt.show()