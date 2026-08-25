import pandas as pd

# Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# Select a column, e.g., 'insulin' (which is notorious for outliers)
col = 'insulin'

# Calculate Q1 (25th percentile) and Q3 (75th percentile)
Q1 = df[col].quantile(0.25)
print(f"Q1: {Q1}")
Q3 = df[col].quantile(0.75)
print(f"Q3: {Q3}")
IQR = Q3 - Q1 # The range of the middle 50% of the data
print(f"IQR: {IQR}")

# Define bounds
lower_bound = Q1 - 1.5 * IQR
print(f"Lower Bound: {lower_bound}")
upper_bound = Q3 + 1.5 * IQR
print(f"Upper Bound: {upper_bound}")

# Identify outliers
outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

print(f"Detected {len(outliers)} outliers in {col}")
print(f"Upper bound for {col}: {upper_bound}")

#plotting the data with outliers
import matplotlib.pyplot as plt
plt.boxplot(df[col], vert=False)
plt.title(f"Boxplot of {col} with Outliers")
plt.xlabel(col)
plt.show()
