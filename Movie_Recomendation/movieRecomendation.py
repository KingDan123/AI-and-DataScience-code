# Import essential libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

# Install dependencies if needed:
# pip install kagglehub
import kagglehub

# Download the dataset using kagglehub
path = kagglehub.dataset_download("parasharmanas/movie-recommendation-system")
print("Dataset downloaded to path:", path)

# Update file paths according to the downloaded structure 
# (Adjust file names if your dataset uses specific subfolders or names)
import os
print("Files in dataset path:", os.listdir(path))

# Assuming standard MovieLens file names or equivalent CSVs within the download folder:
# Let's load movies and ratings safely:
# (If your files are in a subfolder or have different names, update the filename strings below)
movies_file = os.path.join(path, "movies.csv") # Replace with exact filename if different
ratings_file = os.path.join(path, "ratings.csv") # Replace with exact filename if different

# Fallback check or direct load:
movies_df = pd.read_csv(movies_file)
ratings_df = pd.read_csv(ratings_file)

print("Movies Dataset Shape:", movies_df.shape)
print("Ratings Dataset Shape:", ratings_df.shape)
display(movies_df.head())
display(ratings_df.head())

# Set plotting style
sns.set_theme(style="whitegrid")

# Merge datasets to analyze rating distributions per movie
movie_ratings = pd.merge(ratings_df, movies_df, on='movieId')

# Descriptive Statistics of Ratings
print("--- Descriptive Statistics of Ratings ---")
print(movie_ratings['rating'].describe())

# Measures of Central Tendency and Spread
mean_rating = movie_ratings['rating'].mean()
median_rating = movie_ratings['rating'].median()
std_rating = movie_ratings['rating'].std()
print(f"\nMean Rating: {mean_rating:.2f}")
print(f"Median Rating: {median_rating:.2f}")
print(f"Standard Deviation: {std_rating:.2f}")

# Visualization: Distribution of Movie Ratings (Fixed Seaborn palette warning)
plt.figure(figsize=(8, 4))
sns.countplot(data=movie_ratings, x='rating', hue='rating', palette='viridis', legend=False)
plt.title('Distribution of Movie Ratings (Central Tendency & Spread)')
plt.xlabel('Rating Score')
plt.ylabel('Count')
plt.show()

# Check for missing values
print("Missing values in Movies:\n", movies_df.isnull().sum())
print("Missing values in Ratings:\n", ratings_df.isnull().sum())

# Drop missing records if any
movies_df.dropna(inplace=True)
ratings_df.dropna(inplace=True)

# Feature Engineering: Extract and One-Hot Encode Genres
# Genres are typically pipe-separated e.g., "Action|Adventure|Sci-Fi"
genres_encoded = movies_df['genres'].str.get_dummies(sep='|')
movies_processed = pd.concat([movies_df, genres_encoded], axis=1)

# Display processed features shape
print("Processed Movie Features Shape:", movies_processed.shape)
display(movies_processed.head(3))

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Select numerical genre features for clustering
feature_cols = genres_encoded.columns.tolist()
X = movies_processed[feature_cols]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Determine optimal K using the Elbow Method (Inertia)
inertia = []
K_range = range(2, 10)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plotting the Elbow Curve
plt.figure(figsize=(6, 3))
plt.plot(K_range, inertia, marker='o', linestyle='-', color='b')
plt.title('Elbow Method For Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.show()

# Fit final K-Means model with optimal K (e.g., K=5)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
movies_processed['Cluster'] = kmeans.fit_predict(X_scaled)

print("Cluster assignment preview:")
display(movies_processed[['title', 'genres', 'Cluster']].head())

from sklearn.metrics import silhouette_score

# Evaluate Clustering Performance using Silhouette Score
score = silhouette_score(X_scaled, movies_processed['Cluster'])
print(f"Silhouette Score for K-Means Clustering (K={optimal_k}): {score:.4f}")

# Simple Content & Cluster-Based Recommendation Function
def recommend_movies(movie_title, n_recommendations=5):
    if movie_title not in movies_processed['title'].values:
        return f"Movie '{movie_title}' not found in dataset."
    
    # Find the cluster of the given movie
    cluster_id = movies_processed[movies_processed['title'] == movie_title]['Cluster'].values[0]
    
    # Recommend movies from the same cluster
    cluster_movies = movies_processed[movies_processed['Cluster'] == cluster_id]
    recommendations = cluster_movies[cluster_movies['title'] != movie_title]['title'].sample(n=n_recommendations)
    
    return recommendations.tolist()

# Test the recommendation system
test_movie = movies_processed['title'].iloc[0]
print(f"\nBecause you liked '{test_movie}', we recommend:")
for rec in recommend_movies(test_movie, 5):
    print(f" - {rec}")