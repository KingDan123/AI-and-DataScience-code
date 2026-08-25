import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# Clean the data: Impute 0s with median (Day 1 context)
glucose_data = df['glucose'].replace(0, df[df['glucose'] != 0]['glucose'].median())

# 2. Simulation of the Central Limit Theorem
# We take 1000 samples of 30 patients each and calculate the mean for each sample
n_simulations = 1000
sample_size = 30
sample_means = [np.mean(np.random.choice(glucose_data, sample_size)) for _ in range(n_simulations)]

# 3. Visualization
#figsize(width, height) in inches
plt.figure(figsize=(12, 5))

# Plot the original distribution
#subplot(rows, columns, index) => 1 row, 2 columns, first plot
plt.subplot(1, 2, 1)
plt.hist(glucose_data, bins=20, color='salmon', edgecolor='black')
plt.title('Original Glucose Distribution (Raw Data)')
plt.xlabel('Glucose Level')

# Plot the distribution of sample means (The CLT "Magic")
#subplot(rows, columns, index) => 1 row, 2 columns, second plot
plt.subplot(1, 2, 2)
plt.hist(sample_means, bins=20, color='skyblue', edgecolor='black')
plt.title(f'Distribution of Sample Means (n={sample_size})')
plt.xlabel('Sample Mean Glucose')

plt.tight_layout()
plt.show()

# 4. Statistical Verification
print(f"Population Mean: {np.mean(glucose_data):.2f}")
print(f"Mean of Sample Means: {np.mean(sample_means):.2f}")