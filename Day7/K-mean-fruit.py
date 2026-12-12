import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# 1. Prepare the fruit dataset
data = {
    "Fruit": [
        "Apple 1",
        "Apple 2",
        "Apple 3",
        "Banana 1",
        "Banana 2",
        "Banana 3",
        "Strawberry 1",
        "Strawberry 2",
        "Strawberry 3",
    ],
    "Weight_g": [180, 200, 190, 120, 115, 130, 12, 10, 15],
    "Sweetness": [5, 6, 5, 8, 9, 8, 7, 8, 7],
}
df = pd.DataFrame(data)

# 2. Extract numeric features for clustering
X = df[["Weight_g", "Sweetness"]].values

# 3. Create the K-Means model (expecting 3 types of fruits)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_
#centroides print(centroids)sw
print("Centroids of the clusters:")
for i, centroid in enumerate(centroids):
    print(f"Cluster {i+1}: Weight = {centroid[0]:.2f} g, Sweetness = {centroid[1]:.2f}")


# 4. Set up the plotting window (1 row, 2 side-by-side subplots)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# --- PLOT 1: BEFORE CLUSTERING ---
ax1.scatter(X[:, 0], X[:, 1], s=100, c="gray", alpha=0.7)
ax1.set_title("Before Clustering (Raw Data)")
ax1.set_xlabel("Weight (grams)")
ax1.set_ylabel("Sweetness Score (1-10)")
ax1.grid(True, linestyle="--", alpha=0.5)

# --- PLOT 2: AFTER CLUSTERING ---
# Dynamic coloring for the 3 discovered groups
colors = ["red", "blue", "green"]
for i in range(3):
    ax2.scatter(
        X[y_kmeans == i, 0],
        X[y_kmeans == i, 1],
        s=100,
        c=colors[i],
        label=f"Cluster {i+1}",
        alpha=0.7,
    )

# Plot the calculated central point (centroid) of each group
ax2.scatter(
    centroids[:, 0],
    centroids[:, 1],
    s=250,
    c="black",
    marker="X",
    label="Centroids",
)
ax2.set_title("After K-Means Clustering")
ax2.set_xlabel("Weight (grams)")
ax2.set_ylabel("Sweetness Score (1-10)")
ax2.legend()
ax2.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

#predict new data
new_data = np.array([[150, 6]])  # Example: a fruit with weight 150g and sweetness 6
predicted_cluster = kmeans.predict(new_data)
print(f"The new fruit belongs to Cluster {predicted_cluster[0] + 1}.")
