import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. Data Loading & Preparation
# ==========================================
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target  # 0 = malignant, 1 = benign (Note: let's invert or map so 1 = Malignant for clinical clarity)
# In sklearn, target: 0 = malignant, 1 = benign. Let's remap: 1 = Malignant, 0 = Benign
y_malignant = np.where(y == 0, 1, 0)

print(f"Dataset Shape: {X.shape}")
print(f"Class Distribution (Malignant=1, Benign=0): \n{pd.Series(y_malignant).value_counts()}")

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y_malignant, test_size=0.2, random_state=42, stratify=y_malignant
)

# ==========================================
# 2. Feature Scaling & Model Training
# ==========================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train a Random Forest Classifier
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train_scaled, y_train)

# ==========================================
# 3. Clinical-Metric Evaluation & Special Requirement
# ==========================================
y_pred = rf_clf.predict(X_test_scaled)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n--- Confusion Matrix ---")
print(cm)
# cm layout: [[TN, FP], [FN, TP]]
tn, fp, fn, tp = cm.ravel()

print("\n--- Clinical Metrics Interpretation (Positive Class = Malignant) ---")
print(f"True Positives (TP): {tp}")
print(f"False Negatives (FN): {fn}")
print(f"False Positives (FP): {fp}")

# Special Requirement: Explicitly state what a False Negative means clinically
print("\n[Clinical Definition of False Negative]:")
print(f"-> {fn} patient(s) with malignant tumors were incorrectly classified as benign.")
print("   Clinical Impact: Delayed medical intervention, progression of cancer, and severe patient risk.")

# Detailed classification report focusing on the positive class
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# ==========================================
# 4. Extension Task: Feature Importance Analysis
# ==========================================
importances = rf_clf.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': data.feature_names,
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\n--- Top 5 Most Important Features for Tumor Characterization ---")
print(feature_importance_df.head(5))

#============================================
#5. cluster analysis
#============================================
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_train_scaled)
cluster_labels = kmeans.predict(X_train_scaled)
#plotting the clusters
import matplotlib.pyplot as plt

plt.scatter(X_train_scaled[:, 0], X_train_scaled[:, 1], c=cluster_labels, cmap='viridis')
plt.title('K-Means Clustering of Breast Cancer Data')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

#=============================================
#6. Dimensionality Reduction for Visualization
#=============================================
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
#stastistics of PCA
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)
print("\n--- PCA Explained Variance ---")
for i, var in enumerate(cumulative_variance):
    explained = explained_variance[i]
    print(f"Component {i+1}: {explained:.4f} variance explained, {var:.4f} cumulative variance explained")
plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=cluster_labels, cmap='viridis')
plt.title('PCA Projection of Breast Cancer Data')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.show()

#==========================================
#7. t-SNE for Non-Linear Dimensionality Reduction
#==========================================
from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, random_state=42)
X_train_tsne = tsne.fit_transform(X_train_scaled)
plt.scatter(X_train_tsne[:, 0], X_train_tsne[:, 1], c=cluster_labels, cmap='viridis')
plt.title('t-SNE Projection of Breast Cancer Data')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.show()

#==========================================
#8. predicting new patient data
#==========================================
def predict_new_patient(new_patient_data):
    """
    Predicts whether a new patient has a malignant or benign tumor based on their features.
    
    Parameters:
    new_patient_data (array-like): A 1D array of feature values for the new patient.
    
    Returns:
    str: 'Malignant' or 'Benign' based on the model's prediction.
    """
    # Scale the new patient data
    new_patient_scaled = scaler.transform([new_patient_data])
    
    # Predict using the trained Random Forest model
    prediction = rf_clf.predict(new_patient_scaled)
    
    return "Malignant" if prediction[0] == 1 else "Benign"
new_patient_example = X_test.iloc[0].values  # Example patient from test set
prediction_result = predict_new_patient(new_patient_example)
print("\n--- New Patient Prediction ---")
print(f"\nPrediction for new patient data: {prediction_result}")

#==========================================
#9. Save the model and scaler for future use
#==========================================
import joblib
# Save the trained model
joblib.dump(rf_clf, './models/clinic_trained_model.pkl')
# Save the scaler
joblib.dump(scaler, './models/clinic_scaler.pkl')

#==========================================
#reuse the model and scaler for new predictions with unseen patient data on GUI
#==========================================
rf_clf = joblib.load('./models/clinic_trained_model.pkl')
scaler = joblib.load('./models/clinic_scaler.pkl')
# Example usage with custom unseen patient data
new_patient_data = X_test.iloc[1].values  # Another example patient from test set
prediction_result = predict_new_patient(new_patient_data)
print(f"\nPrediction for new patient data: {prediction_result}")
