import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# 1. Load Dataset (PIMA Indians Diabetes Dataset)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'Pedigree', 'Age', 'Outcome']
df = pd.read_csv(url, names=cols)

X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Configure and Train the XGBoost Model
# Key Hyperparameters:
# - n_estimators: Number of boosting trees to build
# - max_depth: Maximum depth of each tree (controls model complexity)
# - learning_rate (eta): Shrinks feature weights to prevent overfitting (typically 0.01 to 0.3)
# - subsample: Ratio of training samples used per tree (prevents overfitting)
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='logloss'
)

# Train the model
xgb_model.fit(X_train, y_train)

# 3. Predict & Evaluate
y_pred = xgb_model.predict(X_test)
y_probs = xgb_model.predict_proba(X_test)[:, 1]

print("=== XGBOOST MODEL PERFORMANCE ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.2f}")
print(f"AUC-ROC  : {roc_auc_score(y_test, y_probs):.2f}\n")
print(classification_report(y_test, y_pred))

# 4. Feature Importance Extraction
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("=== FEATURE IMPORTANCE RANKING ===")
print(importance_df.to_string(index=False))