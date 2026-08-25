import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

# 1. Create the dataset from our example (5 drivers, 1D data reshaped for sklearn)
# Driver A: 10, Driver B: 12, Driver C: 50, Driver D: 55, Driver E: 120
X = np.array([10, 12, 50, 55, 120]).reshape(-1, 1)

# 2. Loop through K values from 1 to 4 and calculate Inertia
inertia_values = []
k_range = range(1, 5)

for k in k_range:
    # Using random_state=42 for consistent results
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)

    # kmeans.inertia_ calculates the total sum of squared distances
    inertia_values.append(kmeans.inertia_)

# 3. Print the exact math results to the console
print("--- Calculated Inertia Values ---")
for k, inertia in zip(k_range, inertia_values):
    print(f"K = {k}: Inertia = {inertia:.2f}")

# 4. Plot the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia_values, marker="o", linestyle="-", color="purple")

# Highlight the Elbow point (K=3) with a red circle
plt.scatter(3, inertia_values[2], s=200, color="red", facecolors="none", linewidths=2, label="The Elbow (K=3)")

plt.title("Elbow Method: Delivery Driver Example")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia (Sum of Squared Distances)")
plt.xticks(k_range)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()
plt.show()
