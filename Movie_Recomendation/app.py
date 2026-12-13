from pathlib import Path

import kagglehub
import pandas as pd
import streamlit as st

from recommender import recommend_movies

DATASET_ID = "parasharmanas/movie-recommendation-system"


@st.cache_data(show_spinner="Loading the movie catalogue...")
def load_movies() -> pd.DataFrame:
    dataset_dir = Path(kagglehub.dataset_download(DATASET_ID))
    movies_path = dataset_dir / "movies.csv"
    if not movies_path.is_file():
        raise FileNotFoundError(
            f"Kaggle dataset {DATASET_ID!r} did not contain movies.csv."
        )

    movies = pd.read_csv(movies_path)
    required_columns = {"title", "genres"}
    missing_columns = required_columns.difference(movies.columns)
    if missing_columns:
        raise ValueError(
            "Movie catalogue is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    return movies.dropna(subset=["title", "genres"]).reset_index(drop=True)


st.set_page_config(
    page_title="Movie Match",
    page_icon="🎬",
    layout="centered",
)

st.title("Movie Match")
st.write(
    "Find movies with similar genres. Recommendations use genre overlap, "
    "not viewing history, ratings, or personalized user profiles."
)
st.caption(
    "Catalogue source: Kaggle dataset "
    f"[{DATASET_ID}](https://www.kaggle.com/datasets/{DATASET_ID})."
)

try:
    movies = load_movies()
except Exception as error:
    st.error(f"Could not load the movie catalogue: {error}")
    st.stop()

if movies.empty:
    st.error("The movie catalogue contains no usable title/genre rows.")
    st.stop()

selected_index = st.selectbox(
    "Choose a movie",
    options=range(len(movies)),
    format_func=lambda index: str(movies.iloc[index]["title"]),
)
recommendation_count = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=10,
    value=5,
)

if st.button("Find similar movies", type="primary"):
    selected_movie = movies.iloc[selected_index]
    st.subheader(f"Because you chose {selected_movie['title']}")
    st.caption(f"Genres: {selected_movie['genres']}")

    recommendations = recommend_movies(
        movies,
        selected_index,
        limit=recommendation_count,
    )
    if recommendations.empty:
        st.info("No other movies with overlapping genres were found.")
    else:
        st.dataframe(
            recommendations.rename(
                columns={
                    "title": "Movie",
                    "genres": "Genres",
                    "similarity": "Genre similarity",
                }
            ),
            hide_index=True,
            width="stretch",
        )

st.divider()
st.caption(f"Catalogue size: {len(movies):,} movies")
