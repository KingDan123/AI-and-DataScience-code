import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Preprocessing
df = pd.read_csv('./data/House Price Prediction Dataset.csv')
df_clean = df.drop(columns=['Id'])
df_clean['Condition'] = df_clean['Condition'].map({'Poor': 1, 'Fair': 2, 'Good': 3, 'Excellent': 4})
df_clean['Garage'] = df_clean['Garage'].map({'No': 0, 'Yes': 1})
df_encoded = pd.get_dummies(df_clean, columns=['Location'], drop_first=True, dtype=int)

X_features = df_encoded.drop(columns=['Price'])
y = df_encoded['Price']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

# 2. t-SNE & UMAP Projections
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)

reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
X_umap = reducer.fit_transform(X_scaled)

# 3. K-Means Clustering on Non-Linear Subspace
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels_tsne = kmeans.fit_predict(X_tsne)

print(f"t-SNE Silhouette Score: {silhouette_score(X_tsne, cluster_labels_tsne):.4f}")

# 4. Supervised Regression Evaluation
X_train, X_test, y_train, y_test = train_test_split(X_tsne, y, test_size=0.2, random_state=42)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
print(f"t-SNE Regression R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"t-SNE Regression RMSE: ${np.sqrt(mean_squared_error(y_test, y_pred)):,.2f}")

#plotting t-SNE and UMAP results
plt.figure(figsize=(12, 5))

# Plot t-SNE results
plt.subplot(1, 2, 1)
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=cluster_labels_tsne, cmap='viridis')
plt.title('t-SNE Visualization')
plt.xlabel('Component 1')
plt.ylabel('Component 2')

# Plot UMAP results
plt.subplot(1, 2, 2)
plt.scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels_tsne, cmap='viridis')
plt.title('UMAP Visualization')
plt.xlabel('Component 1')
plt.ylabel('Component 2')

plt.tight_layout()
plt.show()

