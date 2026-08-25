#import Required Libraries
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
#==============================================
#Dataset with 3 features and 1 target variable
#height(inch), weight(pound), age, gender
#==============================================
data = {
    'Height': [5.5, 6.0, 5.8, 5.9, 6.1, 5.7, 5.6, 6.2, 5.4, 5.3],
    'Weight': [150, 180, 160, 170, 190, 155, 145, 200, 140, 135],
    'Age': [25, 30, 28, 35, 40, 22, 27, 32, 24, 29],
    'Gender': ['Male', 'Male', 'Female', 'Male', 'Male', 'Female', 'Female', 'Male', 'Female', 'Female']
}
df = pd.DataFrame(data)
print(df)
#gender to numeric
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
#Standardaize the data
X = df.drop('Gender', axis=1)
y = df['Gender']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#Apply PCA algorithm
pca = PCA()
X_pca = pca.fit(X_scaled)
#pca data print
# 4. Calculate Explained Variance and Cumulative Explained Variance
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("Individual Explained Variance Ratios:", np.round(explained_variance, 4))
print("Cumulative Explained Variance:", np.round(cumulative_variance, 4))

# 5. Automatically decide how many components are needed to retain 95% variance
k_components = np.argmax(cumulative_variance >= 0.95) + 1
print(f"Number of components needed for 95% variance: {k_components}")
#What features are most important for PCA
# 6. Feature Importance based on PCA Loadings
loadings = pca.components_
feature_importance = np.abs(loadings).mean(axis=0)
feature_names = X.columns
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

print("Feature Importance based on PCA Loadings:")
print(importance_df)

# Apply final PCA with the chosen number of components
pca_final = PCA(n_components=2)
X_reduced = pca_final.fit_transform(X_scaled)
X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.3, random_state=42)

# 7. Visualization: Cumulative Explained Variance Plot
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

#Cluster model
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_reduced)

# Add cluster labels to our DataFrame for tracking
df['Cluster'] = cluster_labels
#Visualizing PCA Result
plt.figure(figsize=(10, 6))

# Scatter plot of PCA Component 1 vs Component 2, colored by K-Means Clusters
scatter = plt.scatter(
    X_reduced[:, 0], 
    X_reduced[:, 1], 
    c=cluster_labels, 
    cmap='viridis', 
    s=100, 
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

plt.title('PCA Dimensionality Reduction (3D to 2D) with K-Means Clusters')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(scatter, label='Cluster Group')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()