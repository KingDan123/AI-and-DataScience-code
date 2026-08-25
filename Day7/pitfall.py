import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# 1. Expanded dataset to support testing k up to 10 safely
X = pd.DataFrame({
    'Feature1': [10, 12, 11, 50, 55, 53, 120, 125, 122, 15, 52, 121],
    'Feature2': [15, 18, 16, 52, 58, 54, 125, 130, 127, 19, 56, 124]
})

results = []
# Ensure k max is always less than total samples (k < len(X))
k_range = range(2, min(11, len(X)))

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    results.append({
        'k': k,
        'inertia': kmeans.inertia_,
        'silhouette': silhouette_score(X, labels),
        'davies_bouldin': davies_bouldin_score(X, labels)
    })

results_df = pd.DataFrame(results)
print(results_df)

# Plot all metrics
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].plot(results_df['k'], results_df['inertia'], marker='o')
axes[0].set_xlabel('k')
axes[0].set_ylabel('Inertia')
axes[0].set_title('Elbow Method')
axes[0].grid(True, alpha=0.3)

axes[1].plot(results_df['k'], results_df['silhouette'], marker='s', color='green')
axes[1].set_xlabel('k')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Analysis')
axes[1].grid(True, alpha=0.3)

axes[2].plot(results_df['k'], results_df['davies_bouldin'], marker='^', color='red')
axes[2].set_xlabel('k')
axes[2].set_ylabel('Davies-Bouldin Index')
axes[2].set_title('DB Index')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
