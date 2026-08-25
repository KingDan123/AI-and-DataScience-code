import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Read data from CSV file (Added header=0 to prevent headers becoming data rows)
url = r"C:\Users\User\Desktop\Sage\Code\data\synthetic_patients.csv"
names = ['Exercise_Minutes', 'Glucose', 'BMI', 'Blood_Pressure', 'Outcome']
df = pd.read_csv(url, names=names, header=0)

# 2. CLEANING (Missing Value Imputation)
df['BMI'] = pd.to_numeric(df['BMI'], errors='coerce')
df.loc[0:10, 'BMI'] = 0 
df['BMI'] = df['BMI'].replace(0, df[df['BMI'] > 0]['BMI'].median())

# 3. CORRELATION ANALYSIS
corr_matrix = df.corr()
print("Correlation Matrix:\n", corr_matrix)

# 4. HYPOTHESIS TESTING (Is blood pressure higher in exercisers?)
exercisers = df[df['Exercise_Minutes'] > df['Exercise_Minutes'].median()]['Blood_Pressure']
non_exercisers = df[df['Exercise_Minutes'] <= df['Exercise_Minutes'].median()]['Blood_Pressure']
t_stat, p_val = stats.ttest_ind(exercisers, non_exercisers, equal_var=False)

print(f"\n--- Hypothesis Test ---")
print(f"Exercisers Mean Blood Pressure: {exercisers.mean():.2f}")
print(f"Non-Exercisers Mean Blood Pressure: {non_exercisers.mean():.2f}")
print(f"One-tailed p-value: {p_val/2:.6f}")
#hypothesis testing conclusion
if p_val/2 < 0.05:
    print("Result: Reject Null Hypothesis. Exercisers have significantly different blood pressure.")
else:
    print("Result: Fail to reject Null. No significant difference in blood pressure between groups.")

# 5. PLOTTING
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Heatmap
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax[0])
ax[0].set_title('Correlation Heatmap')

# Scatter Plot (Fixed column names to match the 'names' list)
sns.regplot(x='Exercise_Minutes', y='Blood_Pressure', data=df, ax=ax[1], line_kws={'color':'red'})
ax[1].set_title('Exercise vs Blood Pressure')

plt.tight_layout()
plt.show()
