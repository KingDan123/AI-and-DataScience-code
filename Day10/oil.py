import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load and Preprocess Real Dataset (oil.csv)
df = pd.read_csv(r'./data/oil.csv')
df['date'] = pd.to_datetime(df['date'])
df = df.set_index('date').asfreq('D')
df['oil'] = df['dcoilwtico'].ffill().bfill() # Handle missing weekends/holidays
df = df[['oil']]

print("Dataset Shape:", df.shape)

# 2. Step 1 & 2: Stationarity Check & Determining 'd'
def adf_test(series):
    result = adfuller(series)
    print(f'ADF Statistic: {result[0]:.4f}')
    print(f'p-value: {result[1]:.4f}')

print("--- ADF Test on Original Series ---")
adf_test(df['oil'])

# Apply first-order differencing (d=1)
df_diff = df['oil'].diff().dropna()
print("\n--- ADF Test on Differenced Series (d=1) ---")
adf_test(df_diff)

# 3. Chronological Train-Test Split
train_size = int(len(df) * 0.8)
train_series = df['oil'].iloc[:train_size]
test_series = df['oil'].iloc[train_size:]

# 4. Step 4: Fit ARIMA(1, 1, 1) Model
arima_model = ARIMA(train_series, order=(1, 1, 1))
arima_fit = arima_model.fit()
print("\n--- ARIMA Model Summary ---")
print(arima_fit.summary())

# 5. Step 5: Forecast and Evaluate
arima_forecast = arima_fit.forecast(steps=len(test_series))
arima_forecast.index = test_series.index

# Evaluation Metrics
mae = mean_absolute_error(test_series, arima_forecast)
rmse = np.sqrt(mean_squared_error(test_series, arima_forecast))
mape = np.mean(np.abs((test_series - arima_forecast) / test_series)) * 100
aic = arima_fit.aic
bic = arima_fit.bic

print(f"\n--- Evaluation Results ---")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"AIC:  {aic:.2f}")
print(f"BIC:  {bic:.2f}")

# Plotting Forecast vs Actuals
plt.figure(figsize=(14, 6))
plt.plot(train_series.index[-150:], train_series.iloc[-150:], label='Recent Train Data', color='gray')
plt.plot(test_series.index, test_series, label='Actual Test Data', color='black', alpha=0.8)
plt.plot(test_series.index, arima_forecast, label='ARIMA(1,1,1) Forecast', color='darkorange', linestyle='--', linewidth=2)
plt.title('Crude Oil Price Forecasting using ARIMA', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.show()