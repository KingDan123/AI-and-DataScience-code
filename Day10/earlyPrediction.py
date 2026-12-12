import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# 1. Simulate Multi-Modal Integrated Dataset (Weekly over 3 years = ~157 weeks)
np.random.seed(42)
dates = pd.date_range(start="2023-01-01", end="2025-12-31", freq="W")
n = len(dates)

time = np.arange(n)
temperature = 25 + 5 * np.sin(2 * np.pi * time / 52) + np.random.normal(0, 1, n)
rainfall = np.maximum(0, 50 + 40 * np.cos(2 * np.pi * time / 52) + np.random.normal(0, 10, n))
call_volume = 100 + 2 * rainfall + 3 * temperature + np.random.normal(0, 10, n)

# Target: Disease cases influenced by lagged rain and calls
disease_cases = (
    50 
    + 1.5 * pd.Series(rainfall).shift(3).fillna(method='bfill') 
    + 0.8 * pd.Series(call_volume).shift(1).fillna(method='bfill') 
    + np.random.normal(0, 5, n)
)

df = pd.DataFrame({
    'temperature': temperature,
    'rainfall': rainfall,
    'call_volume': call_volume,
    'disease_cases': disease_cases
}, index=dates)

# 2. Feature Engineering (Lags and Rolling Windows)
df['time'] = np.arange(len(df))
for lag in [1, 2, 3, 4]:
    df[f'rain_lag_{lag}'] = df['rainfall'].shift(lag)
    df[f'call_lag_{lag}'] = df['call_volume'].shift(lag)

# Use min_periods=1 for rolling window to prevent dropping all rows
df['rolling_mean_calls'] = df['call_volume'].shift(1).rolling(window=4, min_periods=1).mean()

# Drop only initial rows where strict lag NaNs occur (e.g., first 4 rows)
df = df.dropna()

print(f"Dataset rows after cleaning: {len(df)}")

# 3. Chronological Train-Test Split (80% Train, 20% Test)
features = ['time', 'temperature', 'rain_lag_3', 'call_lag_1', 'rolling_mean_calls']
target = 'disease_cases'

X = df[features]
y = df[target]

train_size = int(len(df) * 0.8)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# 4. Modelling: Linear Regression (Global Trend & Drivers)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = pd.Series(lr_model.predict(X_test), index=y_test.index)

# 5. Modelling: ARIMA on Residuals (Autocorrelation & Shocks)
train_residuals = y_train - lr_model.predict(X_train)
arima_resid = ARIMA(train_residuals, order=(1, 0, 1))
arima_fit = arima_resid.fit()

residual_forecast = arima_fit.forecast(steps=len(X_test))
residual_forecast.index = X_test.index

# Hybrid Combination Forecast
hybrid_forecast = y_pred_lr + residual_forecast

# 6. Evaluation (RMSE)
rmse = np.sqrt(mean_squared_error(y_test, hybrid_forecast))
print(f"Integrated Hybrid Model Test RMSE: {rmse:.2f}")

# Display Final Experiment Output
results_df = pd.DataFrame({
    'Actual Cases': y_test,
    'Hybrid Forecast': hybrid_forecast
})
print("\n--- Outbreak Early Warning Forecast (Last 5 Weeks) ---")
print(results_df.tail())
