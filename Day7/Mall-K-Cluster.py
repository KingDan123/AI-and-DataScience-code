import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from kneed import KneeLocator
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# =====================================================================
# 1. DATA VISUALIZATION (UNIVARIATE & MULTIVARIATE)
# =====================================================================
df = pd.read_csv(r'.\data\Mall_Customers.csv')

# Univariate Analysis
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df['Age'], kde=True, ax=axes[0], color='skyblue').set_title('Age Distribution')
sns.histplot(df['Annual Income (k$)'], kde=True, ax=axes[1], color='salmon').set_title('Income Distribution')
sns.histplot(df['Spending Score (1-100)'], kde=True, ax=axes[2], color='lightgreen').set_title('Spending Score Distribution')
plt.tight_layout()
plt.show()

# Multivariate Analysis
sns.pairplot(df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']], corner=True)
plt.suptitle('Multivariate Pairplot', y=1.02)
plt.show()

# =====================================================================
# 2. DATA PRE-PROCESSING FOR K-MEANS
# =====================================================================
# Feature Selection
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

# Feature Scaling (Crucial for distance calculations)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =====================================================================
# 3. METRICS TO EVALUATE PERFORMANCE & OPTIMAL K SELECTION
# =====================================================================
inertia = []
silhouette_scores = []
davies_bouldin_scores = []
K_range = range(2, 10)

for k in K_range:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    
    inertia.append(model.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels))
    davies_bouldin_scores.append(davies_bouldin_score(X_scaled, labels))

#identify best k based on inertia, silhouette score, and davies-bouldin index
kl = KneeLocator(K_range, inertia, curve='convex', direction='decreasing')
best_k_inertia = kl.elbow
best_k_silhouette = K_range[np.argmax(silhouette_scores)]
best_k_davies_bouldin = K_range[np.argmin(davies_bouldin_scores)]
print(f"Best k based on Inertia: {best_k_inertia if best_k_inertia is not None else 'Not Found'}")
print(f"Best k based on Silhouette Score: {best_k_silhouette}")
print(f"Best k based on Davies-Bouldin Index: {best_k_davies_bouldin}")

# Plot Evaluation Metrics
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(K_range, inertia, 'bo-')
axes[0].set_title('Elbow Method (Inertia)')
axes[0].set_xlabel('k')

axes[1].plot(K_range, silhouette_scores, 'ro-')
axes[1].set_title('Silhouette Score (Higher = Better)')
axes[1].set_xlabel('k')

axes[2].plot(K_range, davies_bouldin_scores, 'go-')
axes[2].set_title('Davies-Bouldin Index (Lower = Better)')
axes[2].set_xlabel('k')
plt.tight_layout()
plt.show()

# =====================================================================
# 4. BUILDING & VISUALIZING CLUSTERS (Optimal k = 5)
# =====================================================================
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df, 
    x='Annual Income (k$)', 
    y='Spending Score (1-100)', 
    hue='Cluster', 
    palette='Set1', 
    s=80
)
plt.title('K-Means Customer Clusters (k=5)')
plt.show()

# =====================================================================
# 5. INTERPRETATION AND ANALYSIS
# =====================================================================
cluster_profile = df.groupby('Cluster')[features].mean().round(2)
print("=== CLUSTER ARCHETYPE PROFILES ===")
print(cluster_profile)