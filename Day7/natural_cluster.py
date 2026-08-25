import pandas as pd
import matplotlib.pyplot as plt

# Load an unlabeled customer dataset
df = pd.read_csv(r'.\data\Mall_Customers.csv')

# Notice: there is no 'target' column
print("Columns in dataset:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

# Basic exploration
print("\nStatistical Summary:")
print(df.describe())

# Quick scatter to look for visual groupings
plt.scatter(
    df["Annual Income (k$)"], df["Spending Score (1-100)"], alpha=0.6
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Visualizing Natural Customer Clusters")
plt.show()