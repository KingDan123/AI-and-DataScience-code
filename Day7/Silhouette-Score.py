from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np


# Driver dataset
X = np.array([10, 12, 50, 55, 120]).reshape(-1, 1)

# Test K=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X)

# Calculate the score
score = silhouette_score(X, cluster_labels)
print(f"Silhouette Score for K=3: {score:.3f}")

#plot silhouette score for K=2 to K=4
import matplotlib.pyplot as plt

k_values = range(2, 5)
silhouette_scores = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    score = silhouette_score(X, cluster_labels)
    silhouette_scores.append(score)

plt.plot(k_values, silhouette_scores, marker='o')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score for Different Values of K')
plt.show()