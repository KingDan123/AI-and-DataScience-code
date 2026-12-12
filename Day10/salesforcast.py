import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# 1. Load Data
data = {
    'Year': [2008, 2008, 2008, 2008, 2009, 2009, 2009, 2009, 2010, 2010, 2010, 2010],
    'Quarter': ['Q1', 'Q2', 'Q3', 'Q4', 'Q1', 'Q2', 'Q3', 'Q4', 'Q1', 'Q2', 'Q3', 'Q4'],
    'Sales': [20, 30, 39, 60, 40, 51, 62, 81, 50, 64, 74, 95]
}
df = pd.DataFrame(data)
df['Time_Index'] = np.arange(1, len(df) + 1)
df['Period'] = [f"{y} {q}" for y, q in zip(df['Year'], df['Quarter'])]

# 2. Fit Linear Regression Trend Model
X = df[['Time_Index']]
y = df['Sales']

lr = LinearRegression()
lr.fit(X, y)
df['Trend'] = lr.predict(X)

print(f"Regression Equation: Sales = {lr.intercept_:.4f} + {lr.coef_[0]:.4f} * Time_Index")

# 3. Calculate Seasonal Indices
df['MA_4'] = df['Sales'].rolling(window=4).mean()
df['Centered_MA'] = df['MA_4'].rolling(window=2).mean()
df['Ratio_To_MA'] = (df['Sales'] / df['Centered_MA']) * 100

seasonal_ratios = df.groupby('Quarter')['Ratio_To_MA'].mean()
seasonal_indices = (seasonal_ratios / seasonal_ratios.sum()) * 400
print("\nSeasonal Indices:")
print(seasonal_indices)

# 4. Forecast 2011 Q4
future_X = pd.DataFrame({'Time_Index': [21, 22, 23, 24]})
future_trend = lr.predict(future_X)
#future trend print
for i in range(0,4):
    print(f"Forecasted Trend for 2011 Q{i+1}: {future_trend[i]:.2f}")
    
print("\nForecasted Trend Values for 2011 Quarters:")
q4_seasonal_factor = seasonal_indices['Q4'] / 100
forecast_2011_q4 = future_trend[3] * q4_seasonal_factor
print(f"\nSeasonally Adjusted Trend Estimate for 2011 Q4: {forecast_2011_q4:.2f}")

# --- VISUALIZATIONS ---

# Visualization 1: Actual Sales vs Regression Trend Line
plt.figure(figsize=(12, 6))
plt.plot(df['Period'], df['Sales'], marker='o', color='royalblue', linewidth=2, label='Actual Sales')
plt.plot(df['Period'], df['Trend'], color='crimson', linestyle='--', linewidth=2, label=f'Trend Line: Y = {lr.intercept_:.2f} + {lr.coef_[0]:.2f}X')
plt.xticks(rotation=45)
plt.title('Retail Giant Quarterly Sales & Linear Regression Trend (2008–2010)', fontsize=14, fontweight='bold')
plt.xlabel('Period')
plt.ylabel('Sales (Rm)')
plt.legend()
plt.tight_layout()
plt.show()

# Visualization 2: Seasonal Indices Bar Chart
plt.figure(figsize=(8, 5))
sns.barplot(x=seasonal_indices.index, y=seasonal_indices.values, palette='viridis')
plt.axhline(100, color='gray', linestyle='--', label='Average Baseline (100)')
plt.title('Seasonal Indices by Quarter', fontsize=14, fontweight='bold')
plt.xlabel('Quarter')
plt.ylabel('Seasonal Index (%)')
plt.legend()
plt.tight_layout()
plt.show()

# Visualization 3: Historical Data + 2011 Forecast
all_periods = list(df['Period']) + ['2011 Q1', '2011 Q2', '2011 Q3', '2011 Q4']
all_trend = list(df['Trend']) + list(future_trend)
future_forecasts = [None]*12 + list(future_trend * [seasonal_indices['Q1']/100, seasonal_indices['Q2']/100, seasonal_indices['Q3']/100, seasonal_indices['Q4']/100])

plt.figure(figsize=(14, 6))
plt.plot(df['Period'], df['Sales'], marker='o', color='royalblue', label='Historical Sales')
plt.plot(all_periods, all_trend, color='crimson', linestyle='--', label='Projected Trend')
plt.plot(all_periods, future_forecasts, marker='s', color='forestgreen', linestyle='-', label='Seasonally Adjusted Forecast (2011)')
plt.xticks(rotation=45)
plt.title('Sales Forecast including Seasonality for 2011', fontsize=14, fontweight='bold')
plt.xlabel('Period')
plt.ylabel('Sales (Rm)')
plt.legend()
plt.tight_layout()
plt.show()