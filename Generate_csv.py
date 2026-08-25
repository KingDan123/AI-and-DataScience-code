import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Generate 200 patients
n_patients = 200

# Features
exercise_min = np.random.normal(150, 50, n_patients).clip(0) # Exercise mins
glucose = np.random.normal(120, 30, n_patients).clip(70)    # Glucose levels
bmi = np.random.normal(28, 6, n_patients).clip(15)          # BMI

# Create Blood Pressure with negative correlation to exercise
# More exercise = lower BP
blood_pressure = 130 - (0.3 * exercise_min) + np.random.normal(0, 8, n_patients)

# Generate Diabetes Outcome (Logistic-like relationship)
# Higher glucose and BMI increase probability of diabetes
logit = -5 + (0.03 * glucose) + (0.1 * bmi) - (0.01 * exercise_min)
prob_diabetes = 1 / (1 + np.exp(-logit))
outcome = np.random.binomial(1, prob_diabetes)

# Assemble DataFrame
df = pd.DataFrame({
    'Exercise_Minutes': exercise_min,
    'Glucose': glucose,
    'BMI': bmi,
    'Blood_Pressure': blood_pressure,
    'Outcome': outcome
})

# Save to CSV
df.to_csv('synthetic_patients.csv', index=False)

print("Dataset generated successfully: 'synthetic_patients.csv'")
print(df.head())