import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Generate Synthetic Pima-like Data
# Creating a dummy dataset to simulate clinical metrics
np.random.seed(42) #pop-culture reference. It comes from Douglas Adams' science fiction
n_samples = 100
data = {
    'glucose': np.random.normal(120, 30, n_samples),
    'bmi': np.random.normal(30, 5, n_samples),
    'age': np.random.randint(21, 80, n_samples),
    'outcome': np.random.randint(0, 2, n_samples)
}
df = pd.DataFrame(data)

# Introduce some missing values to simulate real-world 'dirty' data
df.loc[0:10, 'glucose'] = np.nan

# Save to CSV
df.to_csv('synthetic_patients.csv', index=False)

# Split into features (X) and target (y)
X = df.drop('outcome', axis=1)
y = df['outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Build the Scikit-Learn Pipeline
# Pipeline steps: Impute missing values -> Scale features -> Train model
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler()),#calculate distances between data points
    ('classifier', LogisticRegression())
])

# 3. Execution (The Last Step)
# Fit the entire pipeline on training data
pipeline.fit(X_train, y_train)

# Predict on test data
predictions = pipeline.predict(X_test)

# Output results
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy:.2f}")
print("First 5 predictions:", predictions[:5])