import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 1. Prepare Data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
cols = ['preg', 'gluc', 'bp', 'skin', 'ins', 'bmi', 'ped', 'age', 'out']
df = pd.read_csv(url, names=cols)
df = df[df['bmi'] > 0] # Remove invalid BMI

# 2. Assign Features and Target
X = df[['bmi']] # Features
y = df['gluc']  # Target

# 2. Train Model
model = LinearRegression()
model.fit(X, y)

# 3. Predict
y_pred = model.predict(X)

#4. Output coefficients
print(f"Intercept (b): {model.intercept_:.2f}")
print(f"Slope (m): {model.coef_[0]:.2f}")

# 3. Visualize
plt.scatter(X, y, alpha=0.5)
plt.plot(X, model.predict(X), color='red')
plt.title("Simple Linear Regression: BMI vs Glucose")
plt.xlabel("BMI")
plt.ylabel("Glucose")
plt.show()