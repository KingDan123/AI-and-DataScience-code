import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Step 1: Load and prepare data
# Ensure your CSV contains these customized feature names:
df = pd.read_csv(r'./data/Mall_Customers.csv')
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].values

# Step 2: Standardize (essential for Euclidean distances)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Compute linkage matrix using Ward's minimum variance
Z = linkage(X_scaled, method='ward', metric='euclidean')

# Step 4: Extract k=4 clusters first to set an accurate horizontal cut line
k = 4
clusters = fcluster(Z, k, criterion='maxclust')
df['cluster'] = clusters

# Determine the exact merge height for k clusters to draw the cut line dynamically
cut_height = (Z[-k+1, 2] + Z[-k, 2]) / 2

# Plot Dendrogram
plt.figure(figsize=(14, 6))
dendrogram(
    Z, 
    truncate_mode='lastp', 
    p=30, 
    leaf_rotation=90, 
    leaf_font_size=8,
    color_threshold=cut_height
)
plt.axhline(y=cut_height, color='r', linestyle='--', label=f'Cut for {k} clusters (Height ≈ {cut_height:.2f})')
plt.xlabel('Customer Index / Merged Cluster Size')
plt.ylabel('Distance (Ward)')
plt.title('Hierarchical Clustering Dendrogram - Customer Segmentation')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# Step 5: Analyze cluster profiles
print('=== Cluster Counts ===')
print(df['cluster'].value_counts().sort_index())

print('\n=== Cluster Profiles (Mean Values) ===')
profile = df.groupby('cluster')[features].mean().round(2)
print(profile)

# Step 6: Visualize clusters with 2D PCA Projection
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(9, 7))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['cluster'], cmap='viridis', alpha=0.8, s=60)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
plt.title(f'Customer Segments projected onto 2D PCA Space (k={k})')
plt.colorbar(scatter, label='Cluster ID')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()