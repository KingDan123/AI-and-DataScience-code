"""Small, deterministic content-based recommendations from movie genres."""

from __future__ import annotations

import pandas as pd


def _genre_set(value: object) -> set[str]:
    if not isinstance(value, str):
        return set()
    return {
        genre.strip()
        for genre in value.split("|")
        if genre.strip() and genre.strip().lower() != "(no genres listed)"
    }


def recommend_movies(
    movies: pd.DataFrame,
    selected_index: int,
    limit: int = 5,
) -> pd.DataFrame:
    """Rank other movies by Jaccard similarity of their genre sets."""
    required_columns = {"title", "genres"}
    missing_columns = required_columns.difference(movies.columns)
    if missing_columns:
        raise ValueError(
            "Movie data is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if not 0 <= selected_index < len(movies):
        raise IndexError("selected_index is outside the movie catalogue.")
    if limit < 1:
        raise ValueError("limit must be at least 1.")

    selected = movies.iloc[selected_index]
    selected_genres = _genre_set(selected["genres"])
    if not selected_genres:
        return pd.DataFrame(columns=["title", "genres", "similarity"])

    ranked: list[tuple[int, str, str, float]] = []
    for position, (_, row) in enumerate(movies.iterrows()):
        if position == selected_index:
            continue
        candidate_genres = _genre_set(row["genres"])
        union = selected_genres | candidate_genres
        if not union:
            continue
        similarity = len(selected_genres & candidate_genres) / len(union)
        if similarity > 0:
            ranked.append(
                (position, str(row["title"]), str(row["genres"]), similarity)
            )

    ranked.sort(key=lambda result: (-result[3], result[1].casefold(), result[0]))
    return pd.DataFrame(
        [
            {"title": title, "genres": genres, "similarity": similarity}
            for _, title, genres, similarity in ranked[:limit]
        ],
        columns=["title", "genres", "similarity"],
    )
