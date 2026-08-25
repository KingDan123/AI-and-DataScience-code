import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

# 1. Load Data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'Pedigree', 'Age', 'Outcome']
df = pd.read_csv(url, names=cols)
# Preprocessing: Fill zeros in features as they are likely missing values
# Replacing 0 with NaN then with the median
df[['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']] = df[['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']].replace(0, pd.NA)
df.fillna(df.median(), inplace=True)



X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Baseline SVC
baseline_svc = SVC(random_state=42, probability=True)
baseline_svc.fit(X_train, y_train)

base_preds = baseline_svc.predict(X_test)
base_probs = baseline_svc.predict_proba(X_test)[:, 1]

print("=== BASELINE SVC METRICS ===")
print(f"Accuracy : {accuracy_score(y_test, base_preds):.2f}")
print(f"Recall   : {recall_score(y_test, base_preds):.2f}")
print(f"AUC-ROC  : {roc_auc_score(y_test, base_probs):.2f}\n")

# 3. Tuned Pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC(kernel='rbf', probability=True, random_state=42))
])

# Expanded hyperparameter grid
param_grid = {
    'svc__C': [0.1, 1, 5, 10, 50],
    'svc__gamma': ['scale', 'auto', 0.001, 0.01, 0.05]
}

# Optimize for ROC-AUC instead of pure Recall to prevent boundary distortion
grid_search = GridSearchCV(
    pipeline, 
    param_grid, 
    cv=5, 
    scoring='roc_auc',  # <--- Changed from 'recall' to 'roc_auc'
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

tuned_pipeline = grid_search.best_estimator_

tuned_preds = tuned_pipeline.predict(X_test)
tuned_probs = tuned_pipeline.predict_proba(X_test)[:, 1]

print("=== TUNED PIPELINE (SVC + RBF) METRICS ===")
print(f"Best Params found: {grid_search.best_params_}")
print(f"Accuracy : {accuracy_score(y_test, tuned_preds):.2f}")
print(f"Recall   : {recall_score(y_test, tuned_preds):.2f}")
print(f"AUC-ROC  : {roc_auc_score(y_test, tuned_probs):.2f}")