import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Create a synthetic dataset
np.random.seed(42)
hours_studied = np.random.uniform(1, 10, 100)
print(f"Hours Studied: {hours_studied[:5]}")  # Display first 5 values
# Probability equation mapping hours to pass status
z = -4 + 0.9 * hours_studied
print(f"Linear Combination (z): {z[:5]}")  # Display first 5 values
probabilities = 1 / (1 + np.exp(-z))
print(f"Probabilities: {probabilities[:5]}")  # Display first 5 values
# Generate binary outcomes based on probabilities
passed = np.random.binomial(1, probabilities)
print(f"Passed Status: {passed[:5]}")  # Display first 5 values
df = pd.DataFrame({'Hours': hours_studied, 'Passed': passed})

# 2. Split into training and testing sets
X = df[['Hours']]
y = df['Passed']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# 4. Extract model parameters
intercept = model.intercept_[0]
coefficient = model.coef_[0][0]

print(f"Model Formula: log(odds) = {intercept:.4f} + {coefficient:.4f} * Hours")

# 5. Predict probabilities and final classes
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

# Show sample results
sample_results = pd.DataFrame({
    'Hours Checked': X_test['Hours'].values,
    'Probability of Passing': y_prob,
    'Predicted Outcome': y_pred
}).head(3)

print("\nSample Predictions:")
print(sample_results.to_string(index=False))

# 6. Evaluate the model(5.5 hours)
new_student = pd.DataFrame({'Hours': [3.959]})
new_prediction = model.predict(new_student)
new_probability = model.predict_proba(new_student)[:, 1]
print(f"\nPrediction for 5.5 hours of study:")
print(f"  Probability of Passing: {new_probability[0]:.4f}")
print(f"  Predicted Outcome: {'Pass' if new_prediction[0] == 1 else 'Fail'}")
