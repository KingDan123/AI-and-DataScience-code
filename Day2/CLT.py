import numpy as np
import matplotlib.pyplot as plt

# 1. Create a highly skewed population (e.g., 10,000 data points)
population = np.random.exponential(scale=2.0, size=10000)
#population list
population_list = population.tolist()
print(f"Population List: {population_list[:10]}...")  # Print first 10 values for brevity
print(f"Population Mean: {np.mean(population):.2f}")

# 2. Collect sample means (e.g., 1,000 samples, each with 50 data points)
sample_size = 50
sample_means = []
for i in range(1000):
    sample = np.random.choice(population, size=sample_size)
    sample_means.append(np.mean(sample))

# Analyze the distribution of these sample means
print(f"Mean of Sample Means: {np.mean(sample_means):.2f}")
# 3. Visualize
plt.figure(figsize=(12, 5))

# Plot Population
plt.subplot(1, 2, 1)
plt.hist(population, bins=50, color='salmon', edgecolor='black')
plt.title('Skewed Population Distribution')
plt.xlabel('Value')
plt.ylabel('Frequency')

# Plot Sample Means
plt.subplot(1, 2, 2)
plt.hist(sample_means, bins=50, color='skyblue', edgecolor='black')
plt.title(f'Distribution of Sample Means (n={sample_size})')
plt.xlabel('Sample Mean')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()