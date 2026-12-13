# Movie Match

A Streamlit demo that recommends movies with overlapping genres. It ranks candidates by Jaccard similarity:

```text
similarity = shared genres / all distinct genres in either movie
```

This is a simple, deterministic **content-based** baseline. It does not use ratings, collaborative filtering, viewing history, or personal user profiles. A genre match is not a claim that viewers will like a recommendation.

## Data source and licensing

The app downloads `movies.csv` from the public Kaggle dataset `parasharmanas/movie-recommendation-system` using KaggleHub. Review the dataset page for its provenance, terms, and license before redistributing data or exposing a public demo. The app does not download or use `ratings.csv`.

## Run locally

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment for your operating system, then run:

```bash
python -m pip install -r Movie_Recomendation/requirements.txt
python -m pytest Movie_Recomendation/tests
streamlit run Movie_Recomendation/app.py
```

KaggleHub downloads and caches the dataset on first run; the first launch needs network access. The app validates that `movies.csv` contains `title` and `genres` columns and displays a visible error if data cannot be loaded.

## Deploy on Streamlit Community Cloud

After confirming the dataset terms and testing the app:

1. Push this repository and branch to GitHub.
2. In Streamlit Community Cloud, select **Create app** and connect the repository.
3. Set the branch to `main` after merging this work, or use the feature branch for a preview.
4. Set the app file path to `Movie_Recomendation/app.py`.
5. Deploy and verify the link in a private browser window.

The deployment environment must be able to download the public Kaggle dataset. If the dataset requires credentials or its terms prohibit this use, do not add secrets to the repository; choose a properly licensed dataset or an approved deployment secret and revise the data-access approach.

## Tests

`tests/test_recommender.py` checks ranking, deterministic tie handling, empty genres, and invalid input handling without downloading the dataset.

## Earlier clustering experiment

`train_and_save.py` and the existing files under `models/` preserve an earlier K-Means exploration. They are not required by the current app. The app avoids loading serialized model/data pickle files and instead computes recommendations directly from movie genres.

## Limitations and next steps

- Confirm dataset source and license before public use.
- Add a curated evaluation set and compare recommendations with an appropriate baseline.
- If adding ratings-based personalization, document the user/item split and evaluate ranking with suitable metrics such as Precision@K or NDCG@K.
- Add screenshots and a public demo link after deployment is verified.
