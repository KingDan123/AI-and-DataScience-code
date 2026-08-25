import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score

# 1. Create the driver dataset (Reshaped for scikit-learn)
X = np.array([10, 12, 50, 55, 120]).reshape(-1, 1)

# 2. Calculate Davies-Bouldin Scores for K values from 2 to 4
db_scores = []
k_range = range(2, 5)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    # Calculate Davies-Bouldin score
    score = davies_bouldin_score(X, labels)
    db_scores.append(score)

# 3. Print the text results
print("--- Calculated Davies-Bouldin Scores ---")
for k, score in zip(k_range, db_scores):
    print(f"K = {k}: Davies-Bouldin Score = {score:.4f}")

# 4. Plot the Davies-Bouldin Scores
plt.figure(figsize=(8, 5))
plt.plot(k_range, db_scores, marker="o", linestyle="-", color="orange")

# Highlight the lowest valley (K=3)
plt.scatter(
    3,
    db_scores[1],
    s=200,
    color="darkred",
    facecolors="none",
    linewidths=2,
    label="Optimal K (Lowest Valley)",
)

plt.title("Davies-Bouldin Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Davies-Bouldin Score (Lower is Better)")
plt.xticks(k_range)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()
plt.show()
