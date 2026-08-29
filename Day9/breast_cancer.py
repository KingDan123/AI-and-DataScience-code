import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# Ensure umap-learn is installed: pip install umap-learn
try:
    import umap
except ImportError:
    print("Please install umap-learn using: pip install umap-learn")

# 1. Load and Standardize Dataset
cancer = load_breast_cancer()
X, y = cancer.data, cancer.target
target_names = cancer.target_names  # ['malignant', 'benign']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#print dataset,classes 
print(f"Dataset shape: {X_scaled.shape}, Classes: {target_names}")

# 2. Define Helper for Cluster Alignment & Accuracy
def compute_kmeans_accuracy(embedding, y_true):
    """Runs KMeans and computes accuracy (correcting for cluster label swapping)."""
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    pred_labels = kmeans.fit_predict(embedding)
    
    # Check both label orientations since KMeans cluster index is arbitrary
    acc_normal = accuracy_score(y_true, pred_labels)
    acc_inverted = accuracy_score(y_true, 1 - pred_labels)
    return max(acc_normal, acc_inverted)

# 3. Baseline: Compute PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
pca_acc = compute_kmeans_accuracy(X_pca, y)

# 4. Compute t-SNE configurations
tsne_perps = [5, 15, 25]
tsne_results = {}
for perp in tsne_perps:
    tsne = TSNE(n_components=2, perplexity=perp,learning_rate="auto", random_state=42, init="pca")
    X_tsne = tsne.fit_transform(X_scaled)
    acc = compute_kmeans_accuracy(X_tsne, y)
    tsne_results[perp] = (X_tsne, acc)

# 5. Compute UMAP configurations
umap_configs = [
    {"n_neighbors": 5, "min_dist": 0.01, "title": "UMAP (Strict Local)\nneighbors=5, dist=0.01"},
    {"n_neighbors": 15, "min_dist": 0.1, "title": "UMAP (Balanced)\nneighbors=15, dist=0.1"},
    {"n_neighbors": 50, "min_dist": 0.5, "title": "UMAP (Global Trend)\nneighbors=50, dist=0.5"}
]
umap_results = []
for config in umap_configs:
    reducer = umap.UMAP(
        n_neighbors=config["n_neighbors"], 
        min_dist=config["min_dist"], 
        random_state=42
    )
    X_umap = reducer.fit_transform(X_scaled)
    acc = compute_kmeans_accuracy(X_umap, y)
    umap_results.append((X_umap, acc, config["title"]))

# 6. Plotting Matrix
fig, axes = plt.subplots(2, 4, figsize=(24, 11))
colors = ["#e41a1c", "#377eb8"]  # Red = Malignant, Blue = Benign

# Flatten axes array for simple indexing
ax_list = axes.flatten()

# Format Helper
def plot_embedding(ax, embedding, accuracy, title):
    for idx, color in enumerate(colors):
        mask = y == idx
        ax.scatter(embedding[mask, 0], embedding[mask, 1], c=color, alpha=0.65, s=20, edgecolors="none")
    ax.set_title(f"{title}\nK-Means Acc: {accuracy:.1%}", fontsize=12, fontweight='bold')
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

# Slot 1: Baseline PCA
plot_embedding(ax_list[0], X_pca, pca_acc, "Baseline PCA\n(Linear Linear Vector)")
ax_list[0].legend(target_names, loc="upper right")

# Slots 2-4: t-SNE variations
for i, perp in enumerate(tsne_perps):
    X_tsne, acc = tsne_results[perp]
    plot_embedding(ax_list[i+1], X_tsne, acc, f"t-SNE\nperplexity={perp}")

# Slots 5-7: UMAP variations
for i, (X_umap, acc, title) in enumerate(umap_results):
    plot_embedding(ax_list[i+4], X_umap, acc, title)

# Hide the unused 8th subplot frame
ax_list[7].axis('off')

plt.tight_layout()
plt.show()
