import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# 1. Fetch the PIMA dataset directly from the official web repository
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                'Insulin', 'BMI', 'DiabetesPedigree', 'Age', 'Outcome']
df = pd.read_csv(url, names=column_names)

# We will focus on Glucose, BMI, and Age to match our previous clear example
features = ['Glucose', 'BMI', 'Age']
X = df[features]
y = df['Outcome']

# 2. Split the data into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 4. Extract the trained Intercept (b0) and Weights (b1, b2, b3)
b0 = model.intercept_[0]
b1, b2, b3 = model.coef_[0]

print("=== TRAINED MODEL PARAMETERS ===")
print(f"Intercept (b0) : {b0:.4f}")
print(f"Glucose Weight (b1): {b1:.4f}")
print(f"BMI Weight (b2)    : {b2:.4f}")
print(f"Age Weight (b3)    : {b3:.4f}\n")

# 5. Define the Manual Sigmoid Function
def manual_sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 6. Manual Check: Let's calculate prediction metrics for a sample patient
# Let's take a patient profile: Glucose = 160, BMI = 38, Age = 45
#other profile:Glucose=90, BMI=22, Age=25
sample_glucose = 90
sample_bmi = 22
sample_age = 25

# Step A: Compute Raw Linear Score (z)
z_score = b0 + (b1 * sample_glucose) + (b2 * sample_bmi) + (b3 * sample_age)

# Step B: Pass z-score through the Sigmoid function
calculated_probability = manual_sigmoid(z_score)

# Step C: Compare our manual calculation with Scikit-Learn's built-in prediction engines
sample_df = pd.DataFrame([[sample_glucose, sample_bmi, sample_age]], columns=features)
sklearn_prob = model.predict_proba(sample_df)[0][1] # Probability of Class 1
sklearn_class = model.predict(sample_df)[0]

print("=== STEP-BY-STEP VERIFICATION FOR SAMPLE PATIENT ===")
print(f"Patient Attributes -> Glucose: {sample_glucose}, BMI: {sample_bmi}, Age: {sample_age}")
print(f"1. Calculated Raw Score (z)           : {z_score:.4f}")
print(f"2. Manual Sigmoid Probability Applied  : {calculated_probability * 100:.2f}%")
print(f"3. Scikit-Learn Engine Probability     : {sklearn_prob * 100:.2f}%")
print(f"4. Final Model Diagnosis               : {'Diabetic (1)' if sklearn_class == 1 else 'Healthy (0)'}")