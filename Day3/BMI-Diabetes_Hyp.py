import pandas as pd
from scipy import stats

# Load dataset
url = r"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# Clean: Replace 0s with NaNs or Median (as done in Day 1)
df['bmi'] = df['bmi'].replace(0, df[df['bmi'] > 0]['bmi'].median())

# Separate groups
bmi_diabetic = df[df['outcome'] == 1]['bmi']
bmi_healthy = df[df['outcome'] == 0]['bmi']

# Perform One-Tailed Z-Test
# Calculate means and standard deviations
#z-score = (bmi_diabetic.mean() - bmi_healthy.mean()) / (bmi_diabetic.std()/len(bmi_diabetic)**0.5 + bmi_healthy.std()/len(bmi_healthy)**0.5)
z_score = (bmi_diabetic.mean() - bmi_healthy.mean()) / ((bmi_diabetic.std()**2/len(bmi_diabetic)) + (bmi_healthy.std()**2/len(bmi_healthy)))**0.5
#p-value for one-tailed test
p_one_tailed = stats.norm.sf(z_score)  # sf is the survival function (1 - cdf)
#printing the results
print("\n--- BMI Hypothesis Test (Diabetic vs Healthy) ---")
print(f"Diabetic Mean BMI: {bmi_diabetic.mean():.2f}")
print(f"Healthy Mean BMI: {bmi_healthy.mean():.2f}")
print(f"standard deviation (Diabetic): {bmi_diabetic.std():.2f}")
print(f"standard deviation (Healthy): {bmi_healthy.std():.2f}")
print(f"P-value (one-tailed): {p_one_tailed:.20f}")
#hypothesis testing conclusion
if p_one_tailed < 0.05:
    print("Result: Reject Null Hypothesis. Diabetic patients have significantly higher BMI.")
else:
    print("Result: Fail to reject Null. No significant difference in BMI between groups.")

#plotting the distributions for visual comparison
import matplotlib.pyplot as plt

plt.hist(bmi_diabetic, alpha=0.5, label='Diabetic')
plt.hist(bmi_healthy, alpha=0.5, label='Healthy')
plt.xlabel('BMI')
plt.ylabel('Frequency')
plt.title('Distribution of BMI by Diabetes Status')
plt.legend()
plt.show()