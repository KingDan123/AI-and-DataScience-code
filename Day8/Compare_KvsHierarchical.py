from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time

df = pd.read_csv(r'./data/Mall_Customers.csv')
features = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].values

# Prepare data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Method 1: K-means
start_time = time.time()
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)
kmeans_time = time.time() - start_time

# Method 2: Hierarchical (Agglomerative)
start_time = time.time()
hierarchical = AgglomerativeClustering(n_clusters=4, linkage='ward')
hierarchical_labels = hierarchical.fit_predict(X_scaled)
hierarchical_time = time.time() - start_time

# Compare metrics
metrics = {
    'Metric': ['Silhouette Score', 'Davies-Bouldin Index', 'Computation Time (s)'],
    'K-means': [
        silhouette_score(X_scaled, kmeans_labels),
        davies_bouldin_score(X_scaled, kmeans_labels),
        kmeans_time
    ],
    'Hierarchical': [
        silhouette_score(X_scaled, hierarchical_labels),
        davies_bouldin_score(X_scaled, hierarchical_labels),
        hierarchical_time
    ]
}

metrics_df = pd.DataFrame(metrics)
print(metrics_df)

# Visualize comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: K-means clusters
axes[0].scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap='viridis', alpha=0.6, s=50)
axes[0].scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
                c='red', s=300, marker='X', edgecolors='black')
axes[0].set_xlabel('Feature 1 (scaled)')
axes[0].set_ylabel('Feature 2 (scaled)')
axes[0].set_title(f'K-means Clustering\nSilhouette: {silhouette_score(X_scaled, kmeans_labels):.3f}')
axes[0].grid(True, alpha=0.3)

# Plot 2: Hierarchical clusters
axes[1].scatter(X_scaled[:, 0], X_scaled[:, 1], c=hierarchical_labels, cmap='viridis', alpha=0.6, s=50)
axes[1].set_xlabel('Feature 1 (scaled)')
axes[1].set_ylabel('Feature 2 (scaled)')
axes[1].set_title(f'Hierarchical Clustering\nSilhouette: {silhouette_score(X_scaled, hierarchical_labels):.3f}')
axes[1].grid(True, alpha=0.3)

# Plot 3: Bar chart comparison
x = np.array([0, 1])
width = 0.35
silhouette_scores = [silhouette_score(X_scaled, kmeans_labels), 
                     silhouette_score(X_scaled, hierarchical_labels)]
db_scores = [davies_bouldin_score(X_scaled, kmeans_labels),
             davies_bouldin_score(X_scaled, hierarchical_labels)]

axes[2].bar(x - width/2, silhouette_scores, width, label='Silhouette', color='green', alpha=0.7)
axes[2].bar(x + width/2, db_scores, width, label='Davies-Bouldin', color='red', alpha=0.7)
axes[2].set_xticks(x)
axes[2].set_xticklabels(['K-means', 'Hierarchical'])
axes[2].set_ylabel('Score')
axes[2].set_title('Clustering Quality Comparison')
axes[2].legend()
axes[2].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Output
print(f'K-means: Silhouette={silhouette_score(X_scaled, kmeans_labels):.3f}, '
      f'DB={davies_bouldin_score(X_scaled, kmeans_labels):.3f}, '
      f'Time={kmeans_time:.4f}s')
print(f'Hierarchical: Silhouette={silhouette_score(X_scaled, hierarchical_labels):.3f}, '
      f'DB={davies_bouldin_score(X_scaled, hierarchical_labels):.3f}, '
      f'Time={hierarchical_time:.4f}s')