import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# 1. Sample Data: Features (Square feet, Bedrooms, distance to city center) and Target (Price)
data = {
    'sq_ft': [1500, 2000, 1200, 2500, 1800],
    'bedrooms': [3, 4, 2, 4, 3],
    'dist_to_center': [5, 2, 10, 1, 7]
}
X = pd.DataFrame(data)
y = np.array([300000, 450000, 200000, 550000, 350000])

# 2. Train Model
model = LinearRegression()
model.fit(X, y)

# 3. Predict for a new house
new_house = pd.DataFrame([[2200, 3, 8]], columns=['sq_ft', 'bedrooms', 'dist_to_center'])
prediction = model.predict(new_house)
print(f"Predicted Price: ${prediction[0]:,.2f}")

# 4. Output coefficients
print(f"Intercept (b): {model.intercept_:.2f}")
print(f"Coefficients (m): {model.coef_}")
