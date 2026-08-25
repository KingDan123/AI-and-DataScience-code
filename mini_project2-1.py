import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import norm

# Load Data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['pregnancies', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=columns)
df['bmi'] = df['bmi'].replace(0, np.nan).dropna() # Clean BMI for PDF

# 1. PMF: Pregnancies (Discrete count)
pmf = df['pregnancies'].value_counts(normalize=True).sort_index()
plt.figure(figsize=(10, 4))
sns.barplot(x=pmf.index, y=pmf.values, color='blue')
plt.title("PMF: Pregnancies Distribution")
plt.xlabel("Number of Pregnancies")
plt.ylabel("Probability")
plt.show()


# 2. PDF: BMI (Continuous)
plt.figure(figsize=(10, 4))
sns.kdeplot(df['bmi'], fill=True, color='green')
plt.title("PDF: BMI Distribution")
plt.show()

# 3. Conditional Probability: P(High BMI | Pregnancies > 5)
high_bmi_threshold = 30
prob = df[df['pregnancies'] > 5]['bmi'] > high_bmi_threshold
print(f"P(BMI > 30 | Pregnancies > 5): {prob.mean():.4f}")

# 4. Bayes' Theorem: P(High Risk | High BMI)
# Defining High Risk as outcome == 1
p_high_risk = (df['outcome'] == 1).mean()
p_high_bmi = (df['bmi'] > 30).mean()
p_high_bmi_given_high_risk = (df[df['outcome'] == 1]['bmi'] > 30).mean()
posterior = (p_high_bmi_given_high_risk * p_high_risk) / p_high_bmi
print(f"Posterior Probability of High Risk given High BMI: {posterior:.4f}")

# 5. Central Limit Theorem (CLT)
sample_means = [df['bmi'].sample(30).mean() for _ in range(1000)]
sns.histplot(sample_means, kde=True)
plt.title("CLT: Distribution of Sample Means (n=30)")
plt.show()