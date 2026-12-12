# ============================================================
# EPL PLAYER STATISTICS
# PCA vs t-SNE vs UMAP
# K-Means Evaluation
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans

from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score
)

from scipy.optimize import linear_sum_assignment

import umap.umap_ as umap

import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

FILE_PATH = "./data/FootballDataset/EPL_players 2020.csv"

df = pd.read_csv(FILE_PATH)

print("=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumns:")
print(df.columns.tolist())


# ------------------------------------------------------------
# 2. BASIC DATA INFORMATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DATA TYPES")
print("=" * 70)

print(df.dtypes)


print("\n" + "=" * 70)
print("MISSING VALUES")
print("=" * 70)

missing = df.isnull().sum()

print(
    missing[missing > 0]
    .sort_values(ascending=False)
)


# ------------------------------------------------------------
# 3. CONVERT PERCENTAGE COLUMNS
# ------------------------------------------------------------

for column in df.columns:

    if df[column].dtype == "object":

        values = df[column].astype(str).str.strip()

        percentage_ratio = (
            values.str.endswith("%").mean()
        )

        if percentage_ratio > 0.50:

            df[column] = pd.to_numeric(
                values.str.replace("%", "", regex=False),
                errors="coerce"
            )


# ------------------------------------------------------------
# 4. IDENTIFY TARGET / LABEL
# ------------------------------------------------------------

if "Position" not in df.columns:

    raise ValueError(
        "The dataset must contain a 'Position' column."
    )

y = df["Position"].astype(str)


print("\nPlayer positions:")
print(y.value_counts())


# ------------------------------------------------------------
# 5. SELECT NUMERIC FEATURES
# ------------------------------------------------------------

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()


# Remove identifier
if "Jersey Number" in numeric_columns:

    numeric_columns.remove("Jersey Number")


X_raw = df[numeric_columns].copy()


# ------------------------------------------------------------
# 6. REMOVE FEATURES WITH TOO MANY MISSING VALUES
# ------------------------------------------------------------

missing_ratio = X_raw.isnull().mean()

valid_columns = missing_ratio[
    missing_ratio < 0.60
].index

X_raw = X_raw[valid_columns]


print("\n" + "=" * 70)
print("FEATURE INFORMATION")
print("=" * 70)

print("Number of original numeric features:",
      len(numeric_columns))

print("Number of selected features:",
      X_raw.shape[1])

print("\nSelected features:")
print(X_raw.columns.tolist())


# ------------------------------------------------------------
# 7. MEDIAN IMPUTATION
# ------------------------------------------------------------

imputer = SimpleImputer(
    strategy="median"
)

X_imputed = imputer.fit_transform(X_raw)


# ------------------------------------------------------------
# 8. STANDARDIZATION
# ------------------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X_imputed
)


print("\nScaled matrix shape:",
      X_scaled.shape)


# ============================================================
# 9. K-MEANS CLUSTERING EVALUATION
# ============================================================

classes = np.unique(y)

number_of_clusters = len(classes)

print("\nNumber of actual positions:",
      number_of_clusters)

print("Positions:",
      list(classes))


# ------------------------------------------------------------
# 9.1 CLUSTERING ACCURACY
# ------------------------------------------------------------

def clustering_accuracy(y_true, y_pred):

    """
    Converts arbitrary K-Means cluster IDs into
    the best matching real class labels.

    Example:

    Cluster 0 -> Forward
    Cluster 1 -> Defender
    Cluster 2 -> Midfielder
    Cluster 3 -> Goalkeeper

    and calculates the resulting accuracy.
    """

    true_classes = np.unique(y_true)

    predicted_classes = np.unique(y_pred)

    matrix = np.zeros(
        (
            len(true_classes),
            len(predicted_classes)
        ),
        dtype=int
    )

    for i, true_class in enumerate(true_classes):

        for j, predicted_class in enumerate(
            predicted_classes
        ):

            matrix[i, j] = np.sum(
                (y_true == true_class) &
                (y_pred == predicted_class)
            )


    # Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(
        -matrix
    )

    correct = matrix[
        row_ind,
        col_ind
    ].sum()

    accuracy = correct / len(y_true)

    return accuracy


# ------------------------------------------------------------
# 9.2 EVALUATE AN EMBEDDING
# ------------------------------------------------------------

def evaluate_embedding(
    embedding,
    true_labels,
    n_clusters
):

    kmeans = KMeans(
        n_clusters=n_clusters,
        n_init=20,
        random_state=42
    )

    cluster_labels = kmeans.fit_predict(
        embedding
    )


    accuracy = clustering_accuracy(
        true_labels,
        cluster_labels
    )


    silhouette = silhouette_score(
        embedding,
        cluster_labels
    )


    ari = adjusted_rand_score(
        true_labels,
        cluster_labels
    )


    return {
        "accuracy": accuracy,
        "silhouette": silhouette,
        "ARI": ari,
        "clusters": cluster_labels
    }


# ============================================================
# 10. PCA
# ============================================================

print("\n" + "=" * 70)
print("PCA")
print("=" * 70)


pca = PCA(
    n_components=2,
    random_state=42
)

X_pca = pca.fit_transform(
    X_scaled
)


pca_explained = pca.explained_variance_ratio_

pca_total_variance = pca_explained.sum()


pca_results = evaluate_embedding(
    X_pca,
    y.values,
    number_of_clusters
)


print(
    f"PC1 explained variance: "
    f"{pca_explained[0]:.4f}"
)

print(
    f"PC2 explained variance: "
    f"{pca_explained[1]:.4f}"
)

print(
    f"Total explained variance: "
    f"{pca_total_variance:.4f}"
)

print(
    f"K-Means Accuracy: "
    f"{pca_results['accuracy']:.4f}"
)

print(
    f"Silhouette Score: "
    f"{pca_results['silhouette']:.4f}"
)

print(
    f"ARI: "
    f"{pca_results['ARI']:.4f}"
)


# ============================================================
# 11. t-SNE
# ============================================================

print("\n" + "=" * 70)
print("t-SNE")
print("=" * 70)


perplexities = [5, 15, 25]

tsne_results = {}


for perplexity in perplexities:

    print(
        f"\nRunning t-SNE "
        f"perplexity={perplexity}..."
    )


    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=42
    )


    embedding = tsne.fit_transform(
        X_scaled
    )


    evaluation = evaluate_embedding(
        embedding,
        y.values,
        number_of_clusters
    )


    tsne_results[perplexity] = {
        "embedding": embedding,
        "accuracy": evaluation["accuracy"],
        "silhouette": evaluation["silhouette"],
        "ARI": evaluation["ARI"],
        "clusters": evaluation["clusters"]
    }


    print(
        f"Accuracy: "
        f"{evaluation['accuracy']:.4f}"
    )

    print(
        f"Silhouette: "
        f"{evaluation['silhouette']:.4f}"
    )

    print(
        f"ARI: "
        f"{evaluation['ARI']:.4f}"
    )


# ============================================================
# 12. UMAP GRID
# ============================================================

print("\n" + "=" * 70)
print("UMAP")
print("=" * 70)


n_neighbors_list = [
    5,
    15,
    25,
    50
]

min_dist_list = [
    0.0,
    0.1,
    0.5,
    0.9
]


umap_results = {}


for n_neighbors in n_neighbors_list:

    for min_dist in min_dist_list:

        print(
            f"Running UMAP: "
            f"n_neighbors={n_neighbors}, "
            f"min_dist={min_dist}"
        )


        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric="euclidean",
            random_state=42
        )


        embedding = reducer.fit_transform(
            X_scaled
        )


        evaluation = evaluate_embedding(
            embedding,
            y.values,
            number_of_clusters
        )


        key = (
            n_neighbors,
            min_dist
        )


        umap_results[key] = {

            "embedding": embedding,

            "accuracy":
                evaluation["accuracy"],

            "silhouette":
                evaluation["silhouette"],

            "ARI":
                evaluation["ARI"],

            "clusters":
                evaluation["clusters"]
        }


# ============================================================
# 13. FUNCTION FOR POSITION COLORS
# ============================================================

def plot_embedding(
    ax,
    embedding,
    labels,
    title,
    accuracy=None,
    silhouette=None,
    ari=None
):

    unique_labels = sorted(
        np.unique(labels)
    )


    for label in unique_labels:

        mask = labels == label

        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=30,
            alpha=0.70,
            label=label
        )


    metric_text = ""

    if accuracy is not None:

        metric_text += (
            f"Accuracy={accuracy:.3f}"
        )

    if silhouette is not None:

        metric_text += (
            f" | Silhouette={silhouette:.3f}"
        )

    if ari is not None:

        metric_text += (
            f" | ARI={ari:.3f}"
        )


    ax.set_title(
        f"{title}\n{metric_text}",
        fontsize=10
    )

    ax.set_xlabel(
        "Dimension 1"
    )

    ax.set_ylabel(
        "Dimension 2"
    )

    ax.grid(
        alpha=0.2
    )


# ============================================================
# 14. PCA + t-SNE DASHBOARD
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(17, 13)
)


plot_embedding(
    axes[0, 0],
    X_pca,
    y.values,
    "PCA",
    pca_results["accuracy"],
    pca_results["silhouette"],
    pca_results["ARI"]
)


for ax, perplexity in zip(
    axes.ravel()[1:],
    perplexities
):

    result = tsne_results[
        perplexity
    ]


    plot_embedding(
        ax,
        result["embedding"],
        y.values,
        f"t-SNE — perplexity={perplexity}",
        result["accuracy"],
        result["silhouette"],
        result["ARI"]
    )


axes[0, 0].legend(
    title="Position",
    fontsize=9
)


fig.suptitle(
    "EPL Players: PCA and t-SNE",
    fontsize=18
)


plt.tight_layout()

plt.show()


# ============================================================
# 15. UMAP 4 × 4 GRID
# ============================================================

fig, axes = plt.subplots(
    4,
    4,
    figsize=(20, 20)
)


for row, n_neighbors in enumerate(
    n_neighbors_list
):

    for col, min_dist in enumerate(
        min_dist_list
    ):

        result = umap_results[
            (n_neighbors, min_dist)
        ]


        title = (
            f"n_neighbors={n_neighbors}, "
            f"min_dist={min_dist}"
        )


        plot_embedding(
            axes[row, col],
            result["embedding"],
            y.values,
            title,
            result["accuracy"],
            result["silhouette"],
            result["ARI"]
        )


axes[0, 0].legend(
    title="Position",
    fontsize=8
)


fig.suptitle(
    "UMAP Parameter Comparison — EPL Players",
    fontsize=20
)


plt.tight_layout(
    rect=[0, 0, 1, 0.97]
)


plt.show()


# ============================================================
# 16. CREATE RESULTS DATAFRAME
# ============================================================

results = []


# PCA

results.append({

    "Method": "PCA",

    "Parameter": "-",

    "Accuracy":
        pca_results["accuracy"],

    "Silhouette":
        pca_results["silhouette"],

    "ARI":
        pca_results["ARI"]
})


# t-SNE

for perplexity in perplexities:

    result = tsne_results[
        perplexity
    ]


    results.append({

        "Method": "t-SNE",

        "Parameter":
            f"perplexity={perplexity}",

        "Accuracy":
            result["accuracy"],

        "Silhouette":
            result["silhouette"],

        "ARI":
            result["ARI"]
    })


# UMAP

for (
    n_neighbors,
    min_dist
) in umap_results:

    result = umap_results[
        (n_neighbors, min_dist)
    ]


    results.append({

        "Method": "UMAP",

        "Parameter":
            f"neighbors={n_neighbors}, "
            f"min_dist={min_dist}",

        "Accuracy":
            result["accuracy"],

        "Silhouette":
            result["silhouette"],

        "ARI":
            result["ARI"]
    })


results_df = pd.DataFrame(
    results
)


print("\n" + "=" * 70)
print("COMPLETE RESULTS")
print("=" * 70)

print(
    results_df.sort_values(
        "Accuracy",
        ascending=False
    )
)


# ============================================================
# 17. ACCURACY COMPARISON
# ============================================================

plt.figure(
    figsize=(16, 7)
)


sns.barplot(
    data=results_df,
    x="Parameter",
    y="Accuracy",
    hue="Method"
)


plt.title(
    "K-Means Accuracy Comparison"
)

plt.ylabel(
    "K-Means Accuracy"
)

plt.xlabel(
    "Dimensionality Reduction Configuration"
)

plt.xticks(
    rotation=70,
    ha="right"
)

plt.ylim(
    0,
    1
)

plt.grid(
    axis="y",
    alpha=0.2
)

plt.tight_layout()

plt.show()


# ============================================================
# 18. SILHOUETTE COMPARISON
# ============================================================

plt.figure(
    figsize=(16, 7)
)


sns.barplot(
    data=results_df,
    x="Parameter",
    y="Silhouette",
    hue="Method"
)


plt.title(
    "Silhouette Score Comparison"
)

plt.ylabel(
    "Silhouette Score"
)

plt.xlabel(
    "Configuration"
)

plt.xticks(
    rotation=70,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.2
)

plt.tight_layout()

plt.show()


# ============================================================
# 19. ARI COMPARISON
# ============================================================

plt.figure(
    figsize=(16, 7)
)


sns.barplot(
    data=results_df,
    x="Parameter",
    y="ARI",
    hue="Method"
)


plt.title(
    "Adjusted Rand Index Comparison"
)

plt.ylabel(
    "ARI"
)

plt.xlabel(
    "Configuration"
)

plt.xticks(
    rotation=70,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.2
)

plt.tight_layout()

plt.show()


# ============================================================
# 20. UMAP ACCURACY HEATMAP
# ============================================================

accuracy_matrix = np.zeros(
    (
        len(n_neighbors_list),
        len(min_dist_list)
    )
)


for i, n_neighbors in enumerate(
    n_neighbors_list
):

    for j, min_dist in enumerate(
        min_dist_list
    ):

        accuracy_matrix[i, j] = \
            umap_results[
                (n_neighbors, min_dist)
            ]["accuracy"]


plt.figure(
    figsize=(10, 7)
)


sns.heatmap(
    accuracy_matrix,
    annot=True,
    fmt=".3f",
    xticklabels=min_dist_list,
    yticklabels=n_neighbors_list,
    cmap="viridis"
)


plt.title(
    "UMAP — K-Means Accuracy"
)

plt.xlabel(
    "min_dist"
)

plt.ylabel(
    "n_neighbors"
)

plt.show()


# ============================================================
# 21. UMAP SILHOUETTE HEATMAP
# ============================================================

silhouette_matrix = np.zeros(
    (
        len(n_neighbors_list),
        len(min_dist_list)
    )
)


for i, n_neighbors in enumerate(
    n_neighbors_list
):

    for j, min_dist in enumerate(
        min_dist_list
    ):

        silhouette_matrix[i, j] = \
            umap_results[
                (n_neighbors, min_dist)
            ]["silhouette"]


plt.figure(
    figsize=(10, 7)
)


sns.heatmap(
    silhouette_matrix,
    annot=True,
    fmt=".3f",
    xticklabels=min_dist_list,
    yticklabels=n_neighbors_list,
    cmap="viridis"
)


plt.title(
    "UMAP — Silhouette Score"
)

plt.xlabel(
    "min_dist"
)

plt.ylabel(
    "n_neighbors"
)

plt.show()


# ============================================================
# 22. UMAP ARI HEATMAP
# ============================================================

ari_matrix = np.zeros(
    (
        len(n_neighbors_list),
        len(min_dist_list)
    )
)


for i, n_neighbors in enumerate(
    n_neighbors_list
):

    for j, min_dist in enumerate(
        min_dist_list
    ):

        ari_matrix[i, j] = \
            umap_results[
                (n_neighbors, min_dist)
            ]["ARI"]


plt.figure(
    figsize=(10, 7)
)


sns.heatmap(
    ari_matrix,
    annot=True,
    fmt=".3f",
    xticklabels=min_dist_list,
    yticklabels=n_neighbors_list,
    cmap="viridis"
)


plt.title(
    "UMAP — Adjusted Rand Index"
)

plt.xlabel(
    "min_dist"
)

plt.ylabel(
    "n_neighbors"
)

plt.show()


# ============================================================
# 23. FIND BEST UMAP CONFIGURATION
# ============================================================

best_accuracy = max(
    umap_results.items(),
    key=lambda x: x[1]["accuracy"]
)


best_silhouette = max(
    umap_results.items(),
    key=lambda x: x[1]["silhouette"]
)


best_ari = max(
    umap_results.items(),
    key=lambda x: x[1]["ARI"]
)


print("\n" + "=" * 70)
print("BEST UMAP CONFIGURATIONS")
print("=" * 70)


print(
    "\nBest K-Means Accuracy:"
)

print(
    f"n_neighbors="
    f"{best_accuracy[0][0]}, "
    f"min_dist="
    f"{best_accuracy[0][1]}"
)

print(
    f"Accuracy="
    f"{best_accuracy[1]['accuracy']:.4f}"
)


print(
    "\nBest Silhouette:"
)

print(
    f"n_neighbors="
    f"{best_silhouette[0][0]}, "
    f"min_dist="
    f"{best_silhouette[0][1]}"
)

print(
    f"Silhouette="
    f"{best_silhouette[1]['silhouette']:.4f}"
)


print(
    "\nBest ARI:"
)

print(
    f"n_neighbors="
    f"{best_ari[0][0]}, "
    f"min_dist="
    f"{best_ari[0][1]}"
)

print(
    f"ARI="
    f"{best_ari[1]['ARI']:.4f}"
)


# ============================================================
# 24. FIND OVERALL BEST METHOD
# ============================================================

best_overall = results_df.sort_values(
    ["ARI", "Accuracy"],
    ascending=False
).iloc[0]


print("\n" + "=" * 70)
print("BEST OVERALL POSITION-SEPARATION RESULT")
print("=" * 70)


print(
    f"\nMethod: "
    f"{best_overall['Method']}"
)

print(
    f"Configuration: "
    f"{best_overall['Parameter']}"
)

print(
    f"Accuracy: "
    f"{best_overall['Accuracy']:.4f}"
)

print(
    f"Silhouette: "
    f"{best_overall['Silhouette']:.4f}"
)

print(
    f"ARI: "
    f"{best_overall['ARI']:.4f}"
)


# ============================================================
# 25. SAVE RESULTS
# ============================================================

results_df.to_csv(
    "EPL_dimensionality_reduction_results.csv",
    index=False
)


print(
    "\nResults saved to:"
    " EPL_dimensionality_reduction_results.csv"
)