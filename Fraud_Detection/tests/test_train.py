import numpy as np
import pandas as pd
import pytest

from Fraud_Detection.train import evaluate_predictions, load_dataset, select_threshold


def test_load_dataset_excludes_target_and_identifier(tmp_path):
    dataset = tmp_path / "transactions.csv"
    pd.DataFrame(
        {
            "transaction_id": [1001, 1002, 1003, 1004],
            "amount": [10.0, 90.0, 12.0, 120.0],
            "merchant_category": ["food", "travel", "food", "travel"],
            "is_fraud": [0, 1, 0, 1],
        }
    ).to_csv(dataset, index=False)

    features, labels = load_dataset(dataset)

    assert features.columns.tolist() == ["amount", "merchant_category"]
    assert labels.tolist() == [0, 1, 0, 1]


def test_load_dataset_rejects_non_binary_target(tmp_path):
    dataset = tmp_path / "invalid.csv"
    pd.DataFrame({"amount": [1, 2, 3], "is_fraud": [0, 1, 2]}).to_csv(
        dataset, index=False
    )

    with pytest.raises(ValueError, match="binary labels"):
        load_dataset(dataset)


def test_threshold_selection_uses_supplied_validation_labels():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])

    threshold = select_threshold(labels, probabilities)

    assert threshold == pytest.approx(0.6)


def test_evaluation_reports_confusion_matrix_and_support():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.8, 0.7, 0.9])

    metrics = evaluate_predictions(labels, probabilities, threshold=0.5)

    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["support"] == 4
    assert metrics["positive_support"] == 2
    assert metrics["recall"] == 1.0
