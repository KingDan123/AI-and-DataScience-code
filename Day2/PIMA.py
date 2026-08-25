import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm, binom, gaussian_kde

# Load Dataset
url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv'
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(url, names=column_names)

# Basic Inspection
print(df.head())

# 1. Sample Space and Events
# Sample Space: All patients in the dataset.
# Event A: Patient has Diabetes (Outcome = 1)
# Event B: Glucose > 150
sample_space_size = len(df)
#Event A: Patient has Diabetes (Outcome = 1)
diabetes_events = df[df['Outcome'] == 1]
p_diabetes = len(diabetes_events) / sample_space_size
print(f"Sample Space Size: {sample_space_size}")
print(f"Number of Diabetes Events: {len(diabetes_events)}")
#Event B: Glucose > 150
high_glucose_events = df[df['Glucose'] > 150]
p_high_glucose = len(high_glucose_events) / sample_space_size
print(f"Number of High Glucose Events: {len(high_glucose_events)}")
print(f"P(Glucose > 150): {p_high_glucose:.6f}")

# 2. Conditional Probability
# P(Diabetes | High Glucose)=p(Diabetes AND High Glucose)/p(High Glucose)

p_diabetes_given_high_glucose = len(df[(df['Outcome'] == 1) & (df['Glucose'] > 150)]) / len(high_glucose_events)

#print diabetes probability given high glucose
print(f"P(Diabetes | Glucose > 150): {p_diabetes_given_high_glucose:.6f}")

# 3. Bayes Theorem
# P(High Glucose | Diabetes) * P(Diabetes) / P(High Glucose)
#postrior probability of diabetes given high glucose
#likelihood of high glucose given diabetes
#prior probability of diabetes
#evidence probability of high glucose
p_high_glucose_given_diabetes = len(df[(df['Outcome'] == 1) & (df['Glucose'] > 150)]) / len(diabetes_events)
p_diabetes_bayes = (p_high_glucose_given_diabetes * p_diabetes) / p_high_glucose

print(f"P(High Glucose | Diabetes): {p_high_glucose_given_diabetes:.6f}")
print(f"P(Diabetes): {p_diabetes:.6f}")
print(f"P(High Glucose): {p_high_glucose:.6f}")
print(f"Bayes calculation: {p_diabetes_bayes:.6f}")

# 4. Distributions
# Glucose PDF (Continuous)
glucose_data = df['Glucose']
mu, std = norm.fit(glucose_data)

# Binomial (Modeling Outcome as Bernoulli/Binomial)
# We want to find the probability of EXACTLY 2 failures (k=2)
p_success = p_diabetes # Probability of diabetes
n = len(df) # Number of trials
k = 2 # Number of failures
prob_two_failures = binom.pmf(k, n, p_success)
print(f"Probability of exactly 2 patients having diabetes: {prob_two_failures:.6f}")

# Visualization
plt.figure(figsize=(12, 5))

# Plot 1: Normal Distribution of Glucose
plt.subplot(1, 2, 1)
#kde=>kernel density estimate smoothing the histogram to get a continuous probability density function
sns.histplot(glucose_data, kde=True, stat="density", color='skyblue', label='Observed Data')
#max and min of glucose data for plotting the normal distribution
xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 100)
p = norm.pdf(x, mu, std)
plt.plot(x, p, 'k', linewidth=2, label='Normal Dist.')
plt.title('Glucose Level Distribution (PDF)')
plt.legend()

# Plot 2: PMF of Outcome (Bernoulli/Binomial)
plt.subplot(1, 2, 2)
outcome_counts = df['Outcome'].value_counts(normalize=True)
plt.bar(outcome_counts.index, outcome_counts.values, color=['green', 'red'], alpha=0.7)
plt.xticks([0, 1], ['No Diabetes', 'Diabetes'])
plt.title('PMF of Diabetes Outcome')
plt.ylabel('Probability')

plt.tight_layout()
plt.savefig('pima_probability_analysis.png')

# --- B. Probability Density Function (PDF) of Glucose ---
plt.figure(figsize=(10, 4))
sns.kdeplot(df['Glucose'], fill=True, color='red')
plt.title("PDF: Distribution of Glucose Levels")
plt.xlabel("Glucose Concentration")
plt.ylabel("Density")
plt.show()