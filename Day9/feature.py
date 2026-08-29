import pandas as pd
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

# ==========================================
# 1. Sample Dataset Setup
# ==========================================
data = {
    'Category_HighCard': ['City_A', 'City_B', 'City_C', 'City_A', 'City_B', 'City_C', 'City_A', 'City_C'],
    'IncomeTier': ['Low', 'Medium', 'High', 'Medium', 'High', 'Low', 'High', 'Medium'], # Added for mapping example
    'Feature_1': [1.5, 2.3, 1.8, 3.5, 4.2, 1.1, 2.9, 3.1],
    'Feature_2': [10, 20, 15, 25, 30, 12, 22, 28],
    'Target': [0, 1, 0, 1, 1, 0, 1, 0]
}
df = pd.DataFrame(data)

# ==========================================
# 2. Feature Encoding & Preprocessing
# ==========================================
# Ordinal mapping example
order = {'Low': 0, 'Medium': 1, 'High': 2}
df['IncomeTier_encoded'] = df['IncomeTier'].map(order)

# Separate features and target
X_cat = df[['Category_HighCard']]
X_num = df[['Feature_1', 'Feature_2']]
y = df['Target']

# Target Encoding for High-Cardinality Categorical Features
# Uses integrated out-of-fold cross-validation (cv=5) to eliminate target leakage
encoder = TargetEncoder(smooth="auto", cv=2)
X_encoded_cat = encoder.fit_transform(X_cat, y)

# ==========================================
# 3. Standardization and PCA for Numeric Features
# ==========================================
scaler = StandardScaler()
X_scaled_num = scaler.fit_transform(X_num)

# Automatically select minimum components needed to preserve 95% total variance
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled_num)
print(f"PCA retained {X_pca.shape[1]} component(s) to capture 95% cumulative variance.")

# Combine encoded categoricals with PCA-reduced numerical features
X_processed = pd.DataFrame(X_encoded_cat, columns=['Cat_Encoded']).join(
    pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(X_pca.shape[1])])
)

# ==========================================
# 4. Feature Selection using SelectKBest
# ==========================================
# Selects top 'k' features according to univariate ANOVA F-tests
selector = SelectKBest(score_func=f_classif, k=2)
X_selected = selector.fit_transform(X_processed, y)

print("Final selected feature matrix shape:", X_selected.shape)
print("\nDataFrame Head:\n", df.head())