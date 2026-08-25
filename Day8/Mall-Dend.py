import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv(r'.\data\Mall_Customers.csv')
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Compute linkage matrix
Z = linkage(X_scaled, method='ward', metric='euclidean')

# Plot dendrogram as requested
plt.figure(figsize=(12, 6))
dendrogram(Z, truncate_mode='lastp', p=20, leaf_rotation=90, leaf_font_size=8)
plt.xlabel('Sample Index (or Cluster Size)')
plt.ylabel('Distance')
plt.title('Hierarchical Clustering Dendrogram (Ward Linkage)')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

print("Dendrogram generated successfully.")

#Define how to extract cluster labels from the dendrogram using fcluster
from scipy.cluster.hierarchy import fcluster

# Option A: Extract cluster labels by specifying maximum clusters (k=5)
df['Cluster'] = fcluster(Z, t=5, criterion='maxclust')

# Option B: Extract cluster labels by cutting at a specific distance threshold (e.g., height=6.0)
df['Cluster'] = fcluster(Z, t=6.0, criterion='distance')

#plotting the clusters
plt.figure(figsize=(10, 6))
plt.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], c=df['Cluster'], cmap='viridis')
plt.title('Customer Segmentation based on Hierarchical Clustering')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()