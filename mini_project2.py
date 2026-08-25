import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, norm
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['pregnancies', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=columns)

# 1. Data Cleaning (Using the Pipeline from your previous image)
# We replace 0s with NaN for accurate calculation, then impute
df[['glucose', 'bp', 'skin', 'insulin', 'bmi']] = df[['glucose', 'bp', 'skin', 'insulin', 'bmi']].replace(0, np.nan)
clean_pipe = Pipeline([('imputer', SimpleImputer(strategy='mean'))])
df_clean = pd.DataFrame(clean_pipe.fit_transform(df), columns=columns)

# Objective 1: Distribution Analysis
plt.figure(figsize=(10, 4))
sns.kdeplot(data=df_clean, x='glucose', hue='outcome', fill=True)
plt.title("PDF: Glucose Distribution by Outcome")
plt.show()


# Objective 3: Statistical Hypothesis Testing (t-test)
pos = df_clean[df_clean['outcome'] == 1]['glucose']
neg = df_clean[df_clean['outcome'] == 0]['glucose']
t_stat, p_val = ttest_ind(pos, neg)
print(f"Hypothesis Testing (Glucose): t-statistic={t_stat:.4f}, p-value={p_val:.4f}")

# Objective 4: Correlation Mapping
plt.figure(figsize=(8, 6))
sns.heatmap(df_clean.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.show()


# Objective 5: Bayesian Diagnostic Estimation
# Calculating P(Diabetes | Glucose > 140)
p_diabetes = df_clean['outcome'].mean()
p_high_gluc = (df_clean['glucose'] > 140).mean()
p_high_gluc_given_diab = (df_clean[df_clean['outcome'] == 1]['glucose'] > 140).mean()

# Posterior Probability using Bayes
posterior = (p_high_gluc_given_diab * p_diabetes) / p_high_gluc
print(f"Posterior Probability of Diabetes given Glucose > 140: {posterior:.4f}")