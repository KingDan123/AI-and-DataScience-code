import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

# Simple synthetic dataset (2D) for clear visualization
np.random.seed(42)
X = np.array([
    [1, 2], [1.5, 1.8], [5, 8], [8, 8],
    [1, 0.6], [9, 11], [8, 2], [10, 2]
])

linkage_types = ['single', 'complete', 'average', 'ward']
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, method in enumerate(linkage_types):
    Z = linkage(X, method=method)
    dendrogram(Z, ax=axes[i], labels=[f"P{j+1}" for j in range(len(X))])
    axes[i].set_title(f"{method.capitalize()} Linkage", fontsize=12, fontweight='bold')
    axes[i].set_xlabel("Data Points")
    axes[i].set_ylabel("Distance / Variance")
    axes[i].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Also let's calculate exact distance between two small sample clusters to show numerical examples
# Cluster A: P1(1, 2), P2(1.5, 1.8)
# Cluster B: P3(5, 8), P4(8, 8)
P1, P2 = np.array([1, 2]), np.array([1.5, 1.8])
P3, P4 = np.array([5, 8]), np.array([8, 8])

def euclidean(a, b):
    return np.linalg.norm(a - b)

d13 = euclidean(P1, P3)
d14 = euclidean(P1, P4)
d23 = euclidean(P2, P3)
d24 = euclidean(P2, P4)

distances = [d13, d14, d23, d24]
print(f"Distances between (P1, P2) and (P3, P4):")
print(f"d(P1, P3) = {d13:.2f}")
print(f"d(P1, P4) = {d14:.2f}")
print(f"d(P2, P3) = {d23:.2f}")
print(f"d(P2, P4) = {d24:.2f}")
print(f"Single (Min): {min(distances):.2f}")
print(f"Complete (Max): {max(distances):.2f}")
print(f"Average (Mean): {np.mean(distances):.2f}")