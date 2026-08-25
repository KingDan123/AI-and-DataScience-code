import pandas as pd
import numpy as np

# Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# Instant statistical summary
print(df.describe())

# Mean and Std Dev for BMI
# Calculating key metrics for BMI
mean_bmi = np.mean(df['bmi'])
std_bmi = np.std(df['bmi'], ddof=1)
median_glucose = np.median(df['glucose'])

print(f"Mean BMI: {mean_bmi:.2f}")
print(f"BMI Standard Deviation: {std_bmi:.2f}")
print(f"Median Glucose: {median_glucose}")

# Detecting outliers (Minimum Blood Pressure)
min_bp = np.min(df['bp'])
print(f"Minimum Blood Pressure recorded: {min_bp}")

# Identifying how many records have invalid 0 values for Blood Pressure
invalid_bp_count = df[df['bp'] == 0].shape[0]
print(f"Number of records with invalid Blood Pressure (0): {invalid_bp_count}")

# Impute missing values (represented as 0) with the median
for column in ['glucose', 'bp', 'skin', 'insulin', 'bmi']:
    median_val = df[df[column] != 0][column].median()
    df[column] = df[column].replace(0, median_val) # Replace 0 with the median of non-zero values

print("Missing values successfully imputed with median.")