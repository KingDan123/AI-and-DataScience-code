# ==========================================
# K-Means Clustering on House Price Dataset
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# 1. Load Dataset
# Read the house price dataset from the environment CSV file
df = pd.read_csv(r'.\data\House Price Prediction Dataset.csv')
print("Dataset Shape:", df.shape)

# 2. Data Pre-processing
# Drop non-predictive identifier columns
df_cleaned = df.drop(columns=['Id'])

# Encode categorical variables into numeric format for feature distance calculations
cat_cols = ['Location', 'Condition', 'Garage']
for col in cat_cols:
    le = LabelEncoder()
    df_cleaned[col] = le.fit_transform(df_cleaned[col])

# Select key numerical and encoded features for clustering
features = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt', 'Price']
X = df_cleaned[features]

# Standardize features (mean=0, variance=1) since K-Means uses Euclidean distance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Evaluating Optimal Clusters (Elbow & Silhouette)
inertia_list = []
silhouette_list = {}
k_range = range(2, 6)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    inertia_list.append(kmeans.inertia_)
    silhouette_list[k] = silhouette_score(X_scaled, labels)

print("Inertia across k:", list(zip(k_range, inertia_list)))
print("Silhouette scores across k:", silhouette_list)

# 4. Building K-Means Model with Optimal K (k=3)
optimal_k = 3
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans_final.fit_predict(X_scaled)

# 5. Model Evaluation Metrics
sil_score = silhouette_score(X_scaled, df['Cluster'])
db_score = davies_bouldin_score(X_scaled, df['Cluster'])

print(f"\n--- Model Performance Evaluation ---")
print(f"Silhouette Score (Higher is better): {sil_score:.4f}")
print(f"Davies-Bouldin Index (Lower is better): {db_score:.4f}")

# 6. Cluster Interpretation and Centroid Analysis
cluster_summary = df.groupby('Cluster')[['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt', 'Price']].mean()
print("\n--- Cluster Profile Centroids ---")
print(cluster_summary)

# 7. Visualizing the Built Clusters
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df, 
    x='Area', 
    y='Price', 
    hue='Cluster', 
    palette='viridis', 
    alpha=0.7, 
    edgecolor='w'
)
plt.title('K-Means Clustering: Area vs. Price')
plt.xlabel('Area (sq. ft.)')
plt.ylabel('Price ($)')
plt.legend(title='Cluster Group')
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('kmeans_clusters.png', dpi=300, bbox_inches='tight')
plt.show()
print("\nVisualization generated and saved successfully as 'kmeans_clusters.png'.")