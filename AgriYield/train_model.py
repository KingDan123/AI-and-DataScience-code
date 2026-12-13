"""Train a time-aware crop-yield regression pipeline from the documented CSV."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "models"
TARGET = "hg/ha_yield"
CATEGORICAL_FEATURES = ["area", "item"]
NUMERIC_FEATURES = [
    "year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
REQUIRED_COLUMNS = FEATURES + [TARGET]
RANDOM_STATE = 42


def find_dataset(data_path: Path | None = None) -> Path:
    if data_path is not None:
        if not data_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        return data_path

    candidates = [
        #ROOT / "data" / "df_yield_merged.csv",
        ROOT / "data" / "yield_df.csv",
        #ROOT / "df_yield_merged.csv",
        ROOT / "yield_df.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Crop-yield dataset not found. Download the documented Zenodo dataset "
        "(DOI 10.5281/zenodo.18761663), check its license, and place the CSV "
        "at data/df_yield_merged.csv or pass --data PATH."
    )


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.lower()
    missing_columns = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    cleaned = frame[REQUIRED_COLUMNS].copy()
    for column in NUMERIC_FEATURES + [TARGET]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.dropna(subset=[TARGET, "year"])
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=[TARGET, "year"])
    cleaned["year"] = cleaned["year"].astype(int)
    cleaned = cleaned.drop_duplicates(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("Dataset has no rows with a valid target and year.")
    if (cleaned[TARGET] < 0).any():
        raise ValueError(f"Target {TARGET!r} contains negative yield values.")
    all_missing = [
        column
        for column in FEATURES
        if cleaned[column].isna().all()
    ]
    if all_missing:
        raise ValueError(
            "Dataset has no usable values for feature columns: "
            + ", ".join(all_missing)
        )

    for column in CATEGORICAL_FEATURES:
        cleaned[column] = cleaned[column].where(cleaned[column].notna(), np.nan)

    return cleaned


def split_by_year(
    frame: pd.DataFrame, holdout_years: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = sorted(frame["year"].unique())
    if holdout_years < 1:
        raise ValueError("holdout_years must be at least 1.")
    if len(years) <= holdout_years:
        raise ValueError(
            f"Need more than {holdout_years} distinct years for a time-aware holdout."
        )

    test_years = years[-holdout_years:]
    training = frame[~frame["year"].isin(test_years)].copy()
    testing = frame[frame["year"].isin(test_years)].copy()
    if training.empty or testing.empty:
        raise ValueError("Temporal split produced an empty training or test set.")
    return training, testing


def build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            ),
        ]
    )


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae_hg_per_ha": float(mean_absolute_error(actual, predicted)),
        "rmse_hg_per_ha": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_model(
    data_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    holdout_years: int = 3,
    n_estimators: tuple[int, ...] = (100, 200),
    max_depths: tuple[int | None, ...] = (None, 20),
    min_samples_leaf_values: tuple[int, ...] = (1, 3),
) -> dict:
    frame = load_dataset(data_path)
    train_frame, test_frame = split_by_year(frame, holdout_years)

    years = sorted(train_frame["year"].unique())
    folds = min(5, len(years))
    if folds < 2:
        raise ValueError("Need at least two training years for GroupKFold.")

    x_train = train_frame[FEATURES]
    y_train = train_frame[TARGET]
    x_test = test_frame[FEATURES]
    y_test = test_frame[TARGET]
    groups = train_frame["year"]

    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid={
            "model__n_estimators": list(n_estimators),
            "model__max_depth": list(max_depths),
            "model__min_samples_leaf": list(min_samples_leaf_values),
        },
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=folds),
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train, groups=groups)
    model = search.best_estimator_
    model_prediction = model.predict(x_test)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(x_train, y_train)
    baseline_prediction = baseline.predict(x_test)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "agriyield_final_model.joblib"
    metadata_path = output_dir / "agriyield_metadata.json"
    joblib.dump(model, model_path)

    numeric_ranges = {
        column: {
            "minimum": float(train_frame[column].min()),
            "maximum": float(train_frame[column].max()),
        }
        for column in NUMERIC_FEATURES
    }
    metadata = {
        "dataset": {
            "filename": data_path.name,
            "sha256": sha256_file(data_path),
            "rows_after_cleaning": int(len(frame)),
            "target": TARGET,
            "units": "hg/ha",
        },
        "experiment": {
            "model": "RandomForestRegressor",
            "random_state": RANDOM_STATE,
            "holdout_strategy": "latest distinct years held out from training",
            "holdout_years": [int(year) for year in sorted(test_frame["year"].unique())],
            "training_years": [int(year) for year in years],
            "group_kfold_splits": folds,
            "selection_metric": "grouped cross-validation RMSE",
            "best_cv_rmse_hg_per_ha": float(-search.best_score_),
            "best_parameters": search.best_params_,
            "scikit_learn_version": sklearn.__version__,
            "test_metrics": regression_metrics(y_test, model_prediction),
            "baseline_test_metrics": regression_metrics(y_test, baseline_prediction),
            "limitations": [
                "This is observational historical data, not a causal model.",
                "Temporal evaluation does not guarantee future or farm-level accuracy.",
                "Dataset source, license, and attribution must be checked before redistribution.",
            ],
        },
        "input_options": {
            "areas": sorted(
                str(value) for value in train_frame["area"].dropna().unique()
            ),
            "crops": sorted(
                str(value) for value in train_frame["item"].dropna().unique()
            ),
            "numeric_ranges": numeric_ranges,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--holdout-years", type=int, default=3)
    args = parser.parse_args()

    dataset_path = find_dataset(args.data)
    metadata = train_model(
        dataset_path,
        output_dir=args.output,
        holdout_years=args.holdout_years,
    )
    experiment = metadata["experiment"]
    print(f"Dataset: {dataset_path}")
    print(f"Model: {experiment['model']}")
    print(f"Held-out years: {experiment['holdout_years']}")
    print(f"Test metrics: {json.dumps(experiment['test_metrics'], sort_keys=True)}")
    print(
        "Baseline test metrics: "
        f"{json.dumps(experiment['baseline_test_metrics'], sort_keys=True)}"
    )
    print(f"Model saved to: {args.output / 'agriyield_final_model.joblib'}")


if __name__ == "__main__":
    main()
