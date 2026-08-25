import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Pima dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['pregnancies', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=columns)

# Preprocessing: Fill zeros in insulin and bmi as they are likely missing values
# Replacing 0 with NaN then with the median
df[['insulin', 'bmi']] = df[['insulin', 'bmi']].replace(0, np.nan)
df['insulin'] = df['insulin'].fillna(df['insulin'].median())
df['bmi'] = df['bmi'].fillna(df['bmi'].median())

# 2. Project Setup
# Project Question: How accurately can we estimate a patient's Glucose level using their BMI and Insulin levels?

# 3. Features and Target
X = df[['bmi', 'insulin']]
y = df['glucose']

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Evaluation
y_pred = model.predict(X_test)

# 7. predict for a new patient
new_patient = pd.DataFrame([[30.0, 80.0]], columns=['bmi', 'insulin'])
new_prediction = model.predict(new_patient)
print(f"Predicted Glucose Level for new patient: {new_prediction[0]:.2f}")

# 8. Metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.2f}")