import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 1. Load the Pima dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['pregnancies', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=columns)

# 2. Define Features (X) and Target (y)
# X: BMI, Age, Insulin, Pregnancies
# y: Glucose
X = df[['bmi', 'age', 'insulin', 'pregnancies']]
y = df['glucose']

# 3. Initialize and Train the model
model = LinearRegression()
model.fit(X, y)

# 4. Display coefficients
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("Coefficients showing the impact of each feature:")
print(coefficients)

# 5. Make a prediction for a new patient
# Create a DataFrame with the same column names used in training
new_patient_df = pd.DataFrame([[30.0, 45, 80.0, 2]], columns=['bmi', 'age', 'insulin', 'pregnancies'])

# Predict using the DataFrame
prediction = model.predict(new_patient_df)

print(f"\nPredicted Glucose Level for new patient: {prediction[0]:.2f}")