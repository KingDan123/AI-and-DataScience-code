#problem defnition
print("\n\nStep 1: Problem Definition")
print("Goal: Predict the total number of monthly airline passengers")
print ("Target: number of passengers")
print ("features: month,year")

#import lib
from sklearn.linear_model import LinearRegression

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score,accuracy_score
import numpy as np

#data loading
df=pd.read_csv(r"./data/AirPassengers.csv")
df["Month"]=pd.to_datetime(df["Month"])
df.set_index("Month",inplace=True)
print(df.head(10))
print("--- Data Structure & Inspection ---")
print(f"DataFrame Shape: {df.shape}")
print(f"Data Types:\n{df.dtypes}")
print(f"Missing Values:\n{df.isnull().sum()}\n")
#plot sesonal trend
import matplotlib.pylab as plt
plt.figure(figsize=(12,6))
plt.plot(df.index,df["#Passengers"])
plt.show()

#step 2: Evaluation criteria
print("\n\nStep 2: Evaluation Criteria")
def evaluation_criteria(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    

split_index=int(len(df)*0.8)
train_data=df.iloc[:split_index]
test_data=df.iloc[split_index:]

#decompose the time series
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
decompose=seasonal_decompose(train_data["#Passengers"], model="additive",period=12)

fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
decompose.observed.plot(ax=ax1, color="blue", title="Seasonal Decomposition of Training Data")
ax1.set_ylabel("Observed")
decompose.trend.plot(ax=ax2, color="orange")
ax2.set_ylabel("Trend")
decompose.seasonal.plot(ax=ax3, color="green")
ax3.set_ylabel("Seasonal")
decompose.resid.plot(ax=ax4, color="red", style="o")
ax4.set_ylabel("Residual")
plt.xlabel("Date")
plt.tight_layout()
plt.show()

X_train,y_train=np.arange(len(train_data)).reshape(-1, 1),train_data["#Passengers"]
X_test,y_test=np.arange(len(train_data), len(train_data) + len(test_data)).reshape(-1, 1),test_data["#Passengers"]
lr_model=LinearRegression()
lr_model.fit(X_train,y_train)

lr_pred=lr_model.predict(X_train)
residuals=y_train-lr_pred

arima_model=ARIMA(residuals,order=(1,1,1)).fit()

# To forecast on TEST data:
lr_test_pred = lr_model.predict(X_test)
arima_test_pred = arima_model.forecast(steps=len(test_data))

# Combine predictions
final_predictions = lr_test_pred + arima_test_pred

# Evaluate the model
#MAE, MSE, RMSE
from sklearn.metrics import mean_absolute_error, mean_squared_error
MAE = mean_absolute_error(y_test, final_predictions)
MSE = mean_squared_error(y_test, final_predictions)
RMSE = np.sqrt(MSE)
print(f"Mean Absolute Error (MAE): {MAE:.4f}")
print(f"Mean Squared Error (MSE): {MSE:.4f}")
print(f"Root Mean Squared Error (RMSE): {RMSE:.4f}")

#plot the predictions
plt.figure(figsize=(12,6))
plt.plot(train_data.index, train_data["#Passengers"], label="Train History", color="blue")
plt.plot(test_data.index, test_data["#Passengers"], label="Actual Test Set", color="black", linestyle="-")
plt.plot(test_data.index, final_predictions, label="Predicted Test Set", color="red", linestyle="--")
plt.xlabel("Date")
plt.ylabel("Passengers")
plt.title("Time Series Forecasting")
plt.legend()
plt.show()