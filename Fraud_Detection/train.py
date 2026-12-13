"""Reproducible fraud-classification experiment with validation-only threshold selection."""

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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "credit_card_fraud_10k.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "artifacts"
TARGET = "is_fraud"
IDENTIFIERS = ("transaction_id",)
RANDOM_STATE = 42


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the CSV, excluding the label and identifier from model features."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Pass --data PATH to a permitted CSV file."
        )

    frame = pd.read_csv(path)
    if TARGET not in frame.columns:
        raise ValueError(f"Dataset must contain the target column {TARGET!r}.")
    if frame.empty:
        raise ValueError("Dataset is empty.")

    labels = set(frame[TARGET].dropna().unique())
    if frame[TARGET].isna().any() or not labels.issubset({0, 1}) or len(labels) != 2:
        raise ValueError(f"{TARGET!r} must contain both binary labels 0 and 1.")

    excluded = [column for column in IDENTIFIERS if column in frame.columns]
    features = frame.drop(columns=[TARGET, *excluded])
    if features.empty:
        raise ValueError("Dataset has no usable feature columns.")

    return features, frame[TARGET].astype(int)


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]

    transformers = []
    if numeric:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def evaluate_predictions(
    labels: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int | list[list[int]]]:
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "support": int(len(labels)),
        "positive_support": int(np.asarray(labels).sum()),
    }


def select_threshold(
    labels: pd.Series | np.ndarray, probabilities: np.ndarray
) -> float:
    """Choose the F1-maximizing threshold using validation data only."""
    candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
    scores = [
        f1_score(labels, probabilities >= threshold, zero_division=0)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_experiment(data_path: Path, output_dir: Path) -> dict:
    features, labels = load_dataset(data_path)
    x_train, x_remaining, y_train, y_remaining = train_test_split(
        features,
        labels,
        test_size=0.40,
        stratify=labels,
        random_state=RANDOM_STATE,
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_remaining,
        y_remaining,
        test_size=0.50,
        stratify=y_remaining,
        random_state=RANDOM_STATE,
    )

    minority_count = int(y_train.value_counts().min())
    if minority_count < 2:
        raise ValueError("Training split needs at least two examples of each class.")
    folds = min(5, minority_count)
    cross_validation = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=RANDOM_STATE
    )
    preprocessor = build_preprocessor(x_train)

    candidates = [
        (
            "logistic_regression",
            LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            {"classifier__alpha": [0.1, 1.0, 10.0]},
        ),
        (
            "random_forest",
            RandomForestClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [200],
                "classifier__max_depth": [None, 8],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
    ]

    searches = []
    for name, classifier, parameter_grid in candidates:
        pipeline = Pipeline(
            [("preprocessing", preprocessor), ("classifier", classifier)]
        )
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="average_precision",
            cv=cross_validation,
            n_jobs=-1,
            refit=True,
        )
        search.fit(x_train, y_train)
        searches.append((name, search))

    model_name, best_search = max(
        searches, key=lambda item: item[1].best_score_
    )
    model = best_search.best_estimator_
    validation_probabilities = model.predict_proba(x_validation)[:, 1]
    threshold = select_threshold(y_validation.to_numpy(), validation_probabilities)
    validation_metrics = evaluate_predictions(
        y_validation.to_numpy(), validation_probabilities, threshold
    )

    test_probabilities = model.predict_proba(x_test)[:, 1]
    test_metrics = evaluate_predictions(y_test.to_numpy(), test_probabilities, threshold)

    baseline = DummyClassifier(strategy="prior")
    baseline.fit(x_train, y_train)
    baseline_probabilities = baseline.predict_proba(x_test)[:, 1]
    baseline_metrics = evaluate_predictions(
        y_test.to_numpy(), baseline_probabilities, threshold=0.5
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "fraud_pipeline.joblib")

    results = {
        "dataset": {
            "filename": data_path.name,
            "sha256": sha256_file(data_path),
            "rows": int(len(labels)),
            "positive_rows": int(labels.sum()),
            "positive_prevalence": float(labels.mean()),
            "feature_columns": features.columns.tolist(),
            "excluded_identifier_columns": [
                column for column in IDENTIFIERS if column in pd.read_csv(data_path, nrows=0).columns
            ],
        },
        "experiment": {
            "random_state": RANDOM_STATE,
            "split": {"train": 0.60, "validation": 0.20, "test": 0.20},
            "cross_validation_folds": folds,
            "selection_metric": "average_precision",
            "threshold_selection_metric": "validation_f1",
            "model": model_name,
            "best_cv_average_precision": float(best_search.best_score_),
            "best_parameters": best_search.best_params_,
            "python_library_scikit_learn": sklearn.__version__,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "baseline_test_metrics": baseline_metrics,
            "limitations": [
                "Dataset provenance and license must be verified before public redistribution.",
                "Random stratified evaluation assumes independent, identically distributed rows.",
                "Test-set results are a single estimate and should not be treated as production performance.",
            ],
        },
    }
    with (output_dir / "results.json").open("w", encoding="utf-8") as destination:
        json.dump(results, destination, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    results = run_experiment(args.data, args.output)
    metrics = results["experiment"]["test_metrics"]
    print(f"Selected model: {results['experiment']['model']}")
    print(f"Validation-selected threshold: {metrics['threshold']:.4f}")
    print(f"Test average precision: {metrics['average_precision']:.4f}")
    print(f"Test precision / recall / F1: "
          f"{metrics['precision']:.4f} / {metrics['recall']:.4f} / {metrics['f1']:.4f}")
    print(f"Results saved to: {args.output.resolve() / 'results.json'}")


if __name__ == "__main__":
    main()
