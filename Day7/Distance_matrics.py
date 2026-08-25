import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, pairwise_distances

# 1. Load Dataset
df = pd.read_csv(r'.\data\Mall_Customers.csv')

# 2. Select Features & Scale (Crucial for Distance Metrics)
features = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Compute Distance Matrices
euclidean_dist_matrix = pairwise_distances(X_scaled, metric='euclidean')
manhattan_dist_matrix = pairwise_distances(X_scaled, metric='manhattan')
#matrix print("Euclidean Distance Matrix:\n", euclidean_dist_matrix)
print("Manhattan Distance Matrix:\n", manhattan_dist_matrix)
print("Euclidean Distance Matrix:\n", euclidean_dist_matrix)
# 4. Apply Agglomerative Clustering using Euclidean vs Manhattan Distance
cluster_euclidean = AgglomerativeClustering(n_clusters=5, metric='euclidean', linkage='average')
cluster_manhattan = AgglomerativeClustering(n_clusters=5, metric='manhattan', linkage='average')

df['Cluster_Euclidean'] = cluster_euclidean.fit_predict(X_scaled)
df['Cluster_Manhattan'] = cluster_manhattan.fit_predict(X_scaled)

# 5. Evaluate Segmentation
score_euc = silhouette_score(X_scaled, df['Cluster_Euclidean'], metric='euclidean')
score_man = silhouette_score(X_scaled, df['Cluster_Manhattan'], metric='manhattan')

print(f"Silhouette Score (Euclidean Distance): {score_euc:.4f}")
print(f"Silhouette Score (Manhattan Distance): {score_man:.4f}")

# 6. Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot Euclidean Segmentation
sns.scatterplot(
    data=df, x='Annual Income (k$)', y='Spending Score (1-100)', 
    hue='Cluster_Euclidean', palette='Set1', ax=axes[0], s=70
)
axes[0].set_title('Segmentation: Euclidean Distance')

# Plot Manhattan Segmentation
sns.scatterplot(
    data=df, x='Annual Income (k$)', y='Spending Score (1-100)', 
    hue='Cluster_Manhattan', palette='Set2', ax=axes[1], s=70
)
axes[1].set_title('Segmentation: Manhattan Distance')

plt.tight_layout()
plt.show()