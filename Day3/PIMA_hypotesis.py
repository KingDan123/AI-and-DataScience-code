import pandas as pd
import numpy as np
from scipy import stats
# We compare Glucose levels between patients with diabetes vs without
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# Split into two groups
glucose_diabetic = df[df['outcome'] == 1]['glucose']
glucose_healthy = df[df['outcome'] == 0]['glucose']

t_stat, p_val_pima = stats.ttest_ind(glucose_diabetic, glucose_healthy)

print("\n--- Pima Diabetes Hypothesis Test (Glucose vs Outcome) ---")
print(f"P-value: {p_val_pima:.4e}")
if p_val_pima < 0.05:
    print("Result: Reject Null Hypothesis. Glucose levels are significantly different for diabetic patients.")
else:
    print("Result: Fail to reject Null. No significant difference in glucose.")

#plotting the distributions for visual comparison
import matplotlib.pyplot as plt

plt.hist(glucose_diabetic, alpha=0.5, label='Diabetic')
plt.hist(glucose_healthy, alpha=0.5, label='Healthy')
plt.xlabel('Glucose Level')
plt.ylabel('Frequency')
plt.title('Distribution of Glucose Levels by Diabetes Status')
plt.legend()
plt.show()