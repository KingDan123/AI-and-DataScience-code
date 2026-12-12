import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Smart Movie Recommender System",
    page_icon="🎬",
    layout="centered"
)

# Load saved artifacts securely
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('models/kmeans_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        movies_df = pd.read_pickle('models/movies_processed.pkl')
        return model, scaler, movies_df
    except FileNotFoundError:
        return None, None, None

model, scaler, movies_processed = load_artifacts()

# App Header
st.title("🎬 Smart Movie Recommendation System")
st.markdown("Capstone Project GUI | Powered by K-Means Clustering & Streamlit")

if model is None or movies_processed is None:
    st.error("⚠️️ Saved model artifacts (`kmeans_model.pkl`, `scaler.pkl`, `movies_processed.pkl`) not found! Please run `train_and_save.py` first.")
else:
    st.success("Model and Data loaded successfully!")
    
    # Sidebar User Selection
    st.sidebar.header("Recommendation Controls")
    movie_list = movies_processed['title'].values
    selected_movie = st.sidebar.selectbox("Select a movie you like:", movie_list)
    
    n_recs = st.sidebar.slider("Number of recommendations:", min_value=1, max_value=10, value=5)
    
    if st.sidebar.button("Get Recommendations"):
        # Find movie details
        movie_row = movies_processed[movies_processed['title'] == selected_movie]
        
        if not movie_row.empty:
            cluster_id = movie_row['Cluster'].values[0]
            genres = movie_row['genres'].values[0]
            
            st.markdown(f"### Results for: **{selected_movie}**")
            st.info(f"**Genres:** {genres} | **Assigned Cluster ID:** {cluster_id}")
            
            # Filter recommendations from the same cluster
            cluster_movies = movies_processed[movies_processed['Cluster'] == cluster_id]
            recommendations = cluster_movies[cluster_movies['title'] != selected_movie]
            
            if len(recommendations) >= n_recs:
                rec_sample = recommendations.sample(n=n_recs)
            else:
                rec_sample = recommendations
                
            st.markdown("#### Recommended Movies from the Same Behavioral Cluster:")
            for idx, row in enumerate(rec_sample.iterrows(), 1):
                st.write(f"**{idx}. {row[1]['title']}** *(Genres: {row[1]['genres']})*")
        else:
            st.warning("Selected movie could not be found.")

    # Footer section showing dataset stats
    st.markdown("---")
    st.text(f"Total Movies in Database: {len(movies_processed)}")