import os
import pandas as pd
import numpy as np
import joblib
import kagglehub
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

print("Downloading dataset from Kaggle...")
path = kagglehub.dataset_download("parasharmanas/movie-recommendation-system")

# Load CSV files from the downloaded directory
movies_file = os.path.join(path, "movies.csv")
ratings_file = os.path.join(path, "ratings.csv")

movies_df = pd.read_csv(movies_file)
ratings_df = pd.read_csv(ratings_file)

# Data Cleaning & Feature Engineering
movies_df.dropna(inplace=True)
ratings_df.dropna(inplace=True)

genres_encoded = movies_df['genres'].str.get_dummies(sep='|')
movies_processed = pd.concat([movies_df, genres_encoded], axis=1)

# Model Training Setup
feature_cols = genres_encoded.columns.tolist()
X = movies_processed[feature_cols]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Fit K-Means Model (Optimal K=5)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
movies_processed['Cluster'] = kmeans.fit_predict(X_scaled)

# Save the model, scaler, and processed dataframe for the GUI
joblib.dump(kmeans, 'models/kmeans_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
movies_processed.to_pickle('models/movies_processed.pkl')

print("Success! Model, scaler, and processed data saved successfully as .pkl files.")