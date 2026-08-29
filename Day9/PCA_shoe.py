# Import Required Libraries
import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==============================================
# 1. Load the Physical Fitness Dataset
# ==============================================
# Dropping raw text data here for self-containment. 
df = pd.read_csv(r'./data/pca_synthetic_dataset.csv')
print("Loaded Data Shape:", df.shape)

# ==============================================
# 2. Standardize the Data
# ==============================================
# Unlike the original example, this dataset has no target/label column yet.
# We will use all 6 numeric variables for PCA.
features = df.columns
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# ==============================================
# 3. Visualizing 3 Original Dimensions in 3D
# ==============================================
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Let's map color density based on Calories Burned for reference
scatter = ax.scatter(
    df['Height_cm'], 
    df['Weight_kg'], 
    df['Resting_HR_BPM'], 
    c=df['Calories_Burned'], 
    cmap='viridis',
    s=40,          
    alpha=0.8      
)

ax.set_title('3D Slice of Original Physical Metrics')
ax.set_xlabel('Height (cm)')
ax.set_ylabel('Weight (kg)')
ax.set_zlabel('Resting HR (BPM)')
fig.colorbar(scatter, label='Calories Burned')
plt.show()

# ==============================================
# 4. Apply PCA Algorithm
# ==============================================
pca = PCA()
X_pca = pca.fit(X_scaled)

# Calculate Explained Variance and Cumulative Explained Variance
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("\nIndividual Explained Variance Ratios:", np.round(explained_variance, 4))
print("Cumulative Explained Variance:", np.round(cumulative_variance, 4))

# Automatically decide how many components are needed to retain 95% variance
k_components = np.argmax(cumulative_variance >= 0.95) + 1
print(f"Number of components needed for 95% variance: {k_components}")

# ==============================================
# 5. Feature Importance based on PCA Loadings
# ==============================================
loadings = pca.components_
feature_importance = np.abs(loadings).mean(axis=0)

importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

print("\nFeature Importance based on PCA Loadings:")
print(importance_df)

print("\nImportance of Features for PC1:")
for i, importance in enumerate(loadings[0]):
    print(f"  {features[i]}: {importance:.4f}")

print("Importance of Features for PC2:")
for i, importance in enumerate(loadings[1]):
    print(f"  {features[i]}: {importance:.4f}")

# Apply final PCA reduction with 2 principal components
pca_final = PCA(n_components=2)
X_reduced = pca_final.fit_transform(X_scaled)

# ==============================================
# 6. Visualization: Cumulative Explained Variance Plot
# ==============================================
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='-', color='b')
plt.axhline(y=0.95, color='r', linestyle='--', label='95% Threshold')
plt.title('PCA - Cumulative Explained Variance')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.xticks(range(1, len(cumulative_variance) + 1))
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='lower right')
plt.show()

# ==============================================
# 7. Cluster Model (K-Means)
# ==============================================
# Segmenting the reduced dataset into 3 fitness profile groups
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_reduced)
df['Cluster'] = cluster_labels

# ==============================================
# 8. Visualizing PCA Results
# ==============================================
plt.figure(figsize=(10, 6))

# Scatter plot of PCA Component 1 vs Component 2, colored by K-Means Clusters
scatter = plt.scatter(
    X_reduced[:, 0], 
    X_reduced[:, 1], 
    c=cluster_labels, 
    cmap='plasma', 
    s=70, 
    edgecolors='k', 
    alpha=0.8
)

# Plot the cluster centroids on the PCA space
centroids = kmeans.cluster_centers_
plt.scatter(
    centroids[:, 0], 
    centroids[:, 1], 
    marker='X', 
    s=250, 
    color='red', 
    label='Centroids'
)

plt.title('PCA Dimensionality Reduction (6D to 2D) with Fitness Profile Clusters')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(scatter, label='Cluster Group')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
