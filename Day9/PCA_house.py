# Generate a comprehensive biplot and full PCA component summary plot for the dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv(r'./data/House Price Prediction Dataset.csv')
print("Dataset Shape:", df.shape)
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nFirst 5 Rows:")
print(df.head())
print("\nSummary Statistics:")
print(df.describe())

# Check correlations among numeric features
num_cols = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt', 'Price']
corr_matrix = df[num_cols].corr()
print("Correlation Matrix:")
print(corr_matrix.round(3))

# Check categorical column unique values
print("Categorical Columns Unique Values:")
print("Location:", df['Location'].unique())
print("Condition:", df['Condition'].unique())
print("Garage:", df['Garage'].unique())

# Clean and encode
#drop identifier
df_clean = df.drop(columns=['Id'])
# Encode categorical variables
# Ordinal encoding for Condition
df_clean['Condition'] = df_clean['Condition'].map({'Poor': 1, 'Fair': 2, 'Good': 3, 'Excellent': 4})
# Binary encoding for Garage
df_clean['Garage'] = df_clean['Garage'].map({'No': 0, 'Yes': 1})
# One-Hot Encoding for Location (dropping first to avoid multicollinearity)
df_encoded = pd.get_dummies(df_clean, columns=['Location'], drop_first=True, dtype=int)
print("Features for PCA:")
print(df_encoded.columns.tolist())

# Separate predictors (X) and target (y) to prevent data leakage
X_features = df_encoded.drop(columns=['Price'])
y = df_encoded['Price']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)
# Fit full PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Create full 2D projection scatter with biplot feature vectors
plt.figure(figsize=(10, 8))
plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.3, c='teal', edgecolors='none', label='Observations')

# 4. Variance Explained
explained_var = pca.explained_variance_ratio_
cum_explained_var = np.cumsum(explained_var)

pca_summary = pd.DataFrame({
    'Principal Component': [f'PC{i+1}' for i in range(X_features.shape[1])],
    'Eigenvalue': pca.explained_variance_,
    'Variance Ratio': explained_var,
    'Cumulative Variance Ratio': cum_explained_var
})

print("\nPCA Summary:")
print(pca_summary.round(4).to_string(index=False))

# Plot Scree Plot & Cumulative Variance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scree Plot
axes[0].plot(range(1, X_features.shape[1] + 1), explained_var, 'ro-', linewidth=2)
axes[0].set_title('Scree Plot (Individual Variance Explained)')
axes[0].set_xlabel('Principal Component')
axes[0].set_ylabel('Explained Variance Ratio')
axes[0].set_xticks(range(1, X_features.shape[1] + 1))
axes[0].grid(True, alpha=0.3)

# Cumulative Variance Plot
axes[1].plot(range(1, X_features.shape[1] + 1), cum_explained_var, 'bo-', linewidth=2)
axes[1].axhline(y=0.80, color='g', linestyle='--', label='80% Threshold')
axes[1].set_title('Cumulative Variance Explained')
axes[1].set_xlabel('Number of Principal Components')
axes[1].set_ylabel('Cumulative Variance Ratio')
axes[1].set_xticks(range(1, X_features.shape[1] + 1))
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('pca_scree_variance.png')
plt.close()

# Biplot / Loading Matrix
loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(X_features.shape[1])],
    index=X_features.columns
)
print("\nPCA Loadings (First 4 PCs):")
print(loadings.iloc[:, :4].round(3))

# Scale factor for loading vectors
scale_factor = 2.5
for i, feature in enumerate(X_features.columns):
    plt.arrow(0, 0, pca.components_[0, i] * scale_factor, pca.components_[1, i] * scale_factor,
              color='crimson', alpha=0.8, head_width=0.08, lw=1.5)
    plt.text(pca.components_[0, i] * scale_factor * 1.15, pca.components_[1, i] * scale_factor * 1.15,
             feature, color='black', ha='center', va='center', fontsize=9, fontweight='bold')

plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
plt.axvline(0, color='gray', linestyle='--', alpha=0.5)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% Variance)', fontsize=11, fontweight='bold')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% Variance)', fontsize=11, fontweight='bold')
plt.title('Full 2D PCA Biplot (Observations & Feature Loadings)', fontsize=13, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('full_pca_biplot.png')
plt.close()

# Full PCA summary table
pca_full_df = pd.DataFrame({
    'Component': [f'PC{i+1}' for i in range(len(pca.explained_variance_ratio_))],
    'Eigenvalue': pca.explained_variance_,
    'Explained Variance Ratio (%)': pca.explained_variance_ratio_ * 100,
    'Cumulative Variance (%)': np.cumsum(pca.explained_variance_ratio_) * 100
})

print(pca_full_df.to_string(index=False))

# Get full loading matrix for all components
loadings_full = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(len(X_features.columns))],
    index=X_features.columns
)

print("Full Loading Matrix:")
print(loadings_full.round(3).to_string())
# =====================================================================
# DIMENSIONALITY REDUCTION PROJECTION
# =====================================================================
# Retain 8 PCs to reach ~80% cumulative variance threshold
N_COMPONENTS = 7
pca_reduced = PCA(n_components=N_COMPONENTS)
X_reduced = pca_reduced.fit_transform(X_scaled)

df_pca_final = pd.DataFrame(X_reduced, columns=[f'PC{i+1}' for i in range(N_COMPONENTS)])
print(f"\nFinal Reduced Dataset Shape (Retaining {N_COMPONENTS} PCs):", df_pca_final.shape)


# PCA (retention of 7 components based on prior ~80% variance analysis)
pca = PCA(n_components=7)
X_pca = pca.fit_transform(X_scaled)

# 1. Clustering Analysis (K-Means on PC1-PC7)
inertia = []
sil_scores = []
db_scores = []
k_range = range(2, 10)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    inertia.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(X_pca, labels))
    db_scores.append(davies_bouldin_score(X_pca, labels))

print("Clustering Metrics across K:")
for k, inertia_val, sil, db in zip(k_range, inertia, sil_scores, db_scores):
    print(f"K={k}: Inertia={inertia_val:.2f}, Silhouette={sil:.4f}, DB={db:.4f}")

# Optimal K = 3 (matches 3 key location clusters found in PC1/PC2 biplot)
kmeans_opt = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans_opt.fit_predict(X_pca)
df_encoded['Cluster'] = cluster_labels

# 2. Prediction Model (Price prediction using Original Features vs PCA Reduced Features)
X_orig = df_encoded.drop(columns=['Price', 'Cluster'])
y = df_encoded['Price']

X_train_o, X_test_o, y_train, y_test = train_test_split(X_orig, y, test_size=0.2, random_state=42)

# Model on Original Features
rf_orig = RandomForestRegressor(n_estimators=100, random_state=42)
rf_orig.fit(X_train_o, y_train)
y_pred_o = rf_orig.predict(X_test_o)
r2_orig = r2_score(y_test, y_pred_o)
rmse_orig = np.sqrt(mean_squared_error(y_test, y_pred_o))

# Model on PCA Features (PC1-PC7)
X_pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(7)])
X_train_p, X_test_p, _, _ = train_test_split(X_pca_df, y, test_size=0.2, random_state=42)

rf_pca = RandomForestRegressor(n_estimators=100, random_state=42)
rf_pca.fit(X_train_p, y_train)
y_pred_p = rf_pca.predict(X_test_p)
r2_pca = r2_score(y_test, y_pred_p)
rmse_pca = np.sqrt(mean_squared_error(y_test, y_pred_p))

print(f"\nOriginal Model Performance: R2 = {r2_orig:.4f}, RMSE = ${rmse_orig:,.2f}")
print(f"PCA Reduced Model Performance: R2 = {r2_pca:.4f}, RMSE = ${rmse_pca:,.2f}")

# Profile clusters based on original categorical location attributes
cluster_profiles = df.groupby(df_encoded['Cluster'])[['Area', 'Bedrooms', 'Bathrooms', 'Price', 'Location']].agg({
    'Area': 'mean',
    'Bedrooms': 'mean',
    'Bathrooms': 'mean',
    'Price': 'mean',
    'Location': lambda x: x.mode()[0]
}).reset_index()

print("\nCluster Characteristics:")
print(cluster_profiles.to_string(index=False))

# Plot clusters on PC1 & PC2
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.6)
plt.xlabel('PC1 (Location & Urban Spectrum)')
plt.ylabel('Location Sub-dimension')
plt.title('K-Means Clusters (K=3) mapped on PC1 vs PC2 Subspace')
plt.colorbar(scatter, label='Cluster ID')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Check feature importances for PCA model
importances = rf_pca.feature_importances_
pc_names = [f'PC{i+1}' for i in range(7)]
fi_df = pd.DataFrame({'Component': pc_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)
print("PCA Feature Importances for Price Prediction:")
print(fi_df.to_string(index=False))

#new data prediction house price prediction using PCA model with feature name
new_data = pd.DataFrame([[0.5, 0.3, 0.8, 0.2, 0.9, 0.4, 0.6]], columns=[f'PC{i+1}' for i in range(7)])
predicted_price = rf_pca.predict(new_data)
#print predicted price with formatting
print(f"Predicted Price for New Data: ${predicted_price[0]:,.2f}")
