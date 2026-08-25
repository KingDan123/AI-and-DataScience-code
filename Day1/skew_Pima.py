import pandas as pd
import numpy as np
from scipy.stats import skew

# Load the Pima Indians Diabetes dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# 1. Symmetrical-like distribution (Glucose)
# Glucose levels often follow a roughly normal, bell-shaped distribution
skew_glucose = skew(df['glucose'])
print(f"Skewness of Glucose: {skew_glucose:.2f}") 
# Expected: Near 0, indicating a relatively symmetric distribution.

# 2. Positive Skew (Diabetes Pedigree Function)
# Most patients have lower scores, with a few high-value outliers pulling the tail right
skew_pedigree = skew(df['pedigree'])
print(f"Skewness of Diabetes Pedigree: {skew_pedigree:.2f}") 
# Expected: > 0 (Positive skew)

# 3. Negative Skew (hypothetical/example context)
# In many datasets, features like 'Age' can show negative skew if the population 
# is older, though in this dataset, it is often positive. 
# Let's check 'bp' (after cleaning zeros) for an example
df['bp'] = df['bp'].replace(0, df['bp'].median())
skew_bp = skew(df['bp'])
print(f"Skewness of Blood Pressure: {skew_bp:.2f}")
# Depending on the distribution, this will show the direction of asymmetry.
import matplotlib.pyplot as plt

# Plotting the Glucose distribution
plt.hist(df['glucose'], bins=20, color='skyblue', edgecolor='black')
plt.title('Distribution of Glucose Levels')
plt.xlabel('Glucose')
plt.ylabel('Frequency')
plt.show()

# Create a boxplot for BMI to visually identify outliers
plt.boxplot(df['bmi'])
plt.title('BMI Outlier Check')
plt.ylabel('BMI Value')
plt.show()