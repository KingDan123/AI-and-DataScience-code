import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Generate sample data
np.random.seed(42)
ad_spend = np.random.rand(100, 1) * 100  # Ad Spend between 0 and 100
sales = 50 + (2.5 * ad_spend) + np.random.randn(100, 1) * 10  # Y = 50 + 2.5X + noise
print(f"Sample Ad Spend Data (first 5 rows):\n{ad_spend[:5]}")
print(f"Sample Sales Data (first 5 rows):\n{sales[:5]}")

# 2. Assign X and Y
X = ad_spend
y = sales

# 3. Train the model
model = LinearRegression()
model.fit(X, y)

# 4. Predict
y_pred = model.predict(X)

# Output coefficients
print(f"Intercept (b): {model.intercept_[0]:.2f}")
print(f"Slope (m): {model.coef_[0][0]:.2f}")

#new sales data predict
new_ad_spend = np.array([[20], [50], [80]])  # New ad spend values
new_sales_pred = model.predict(new_ad_spend)    
print(f"Predicted Sales for new Ad Spend values:\n{new_sales_pred}")

# 5. Visualize
plt.scatter(X, y, color='blue', label='Actual Sales')
plt.plot(X, y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel("Ad Spend ($)")
plt.ylabel("Sales ($)")
plt.title("Simple Linear Regression: Ad Spend vs Sales")
plt.legend()
plt.show()

