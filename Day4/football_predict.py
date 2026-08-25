from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import numpy as np

# Load the data
df = pd.read_csv(r'.\data\world_cup_data.csv')

# Define Features (X) and Target (y)
X = df[['possession_pct', 'passes_completed', 'shots_on_target']]
y = pd.to_numeric(df['goals_scored'], errors='coerce')

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#show test data
print("Test Data:")
print("X_test")
print(X_test)
print("y_test")
print(y_test)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

#test data and predictions
print("\nPredictions:")
print(y_pred)

# Calculate Metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.2f}")