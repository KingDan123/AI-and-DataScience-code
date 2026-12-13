import pandas as pd
import pytest

from Movie_Recomendation.recommender import recommend_movies


@pytest.fixture
def catalogue():
    return pd.DataFrame(
        {
            "title": [
                "Space Adventure",
                "Space Comedy",
                "Space Drama",
                "Romantic Story",
                "Unclassified",
            ],
            "genres": [
                "Adventure|Sci-Fi",
                "Comedy|Sci-Fi",
                "Adventure|Drama|Sci-Fi",
                "Romance",
                "(no genres listed)",
            ],
        }
    )


def test_recommends_highest_genre_overlap_first(catalogue):
    results = recommend_movies(catalogue, selected_index=0, limit=3)

    assert results["title"].tolist() == [
        "Space Drama",
        "Space Comedy",
    ]
    assert results["similarity"].tolist() == pytest.approx([2 / 3, 1 / 3])


def test_recommendations_are_deterministic_for_ties(catalogue):
    first = recommend_movies(catalogue, selected_index=0, limit=2)
    second = recommend_movies(catalogue, selected_index=0, limit=2)

    assert first.equals(second)


def test_empty_genres_return_no_results(catalogue):
    results = recommend_movies(catalogue, selected_index=4)

    assert results.empty


@pytest.mark.parametrize(
    ("selected_index", "limit", "error"),
    [
        (8, 5, IndexError),
        (0, 0, ValueError),
    ],
)
def test_invalid_arguments_are_reported(catalogue, selected_index, limit, error):
    with pytest.raises(error):
        recommend_movies(catalogue, selected_index, limit)
