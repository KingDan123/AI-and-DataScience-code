import json

import joblib
import numpy as np
import pandas as pd
import pytest

from AgriYield.train_model import (
    FEATURES,
    TARGET,
    find_dataset,
    load_dataset,
    split_by_year,
    train_model,
)


def sample_frame(years=range(2000, 2008), rows_per_year=8):
    rows = []
    for year in years:
        for index in range(rows_per_year):
            rows.append(
                {
                    "area": "Country A" if index % 2 == 0 else "Country B",
                    "item": "Wheat" if index % 3 == 0 else "Maize",
                    "year": year,
                    "average_rain_fall_mm_per_year": 400 + year % 5 * 10 + index,
                    "pesticides_tonnes": 10 + index * 2,
                    "avg_temp": 18 + index * 0.3,
                    TARGET: 1000 + (year - 2000) * 25 + index * 15,
                }
            )
    return pd.DataFrame(rows)


def test_load_dataset_rejects_missing_required_columns(tmp_path):
    path = tmp_path / "incomplete.csv"
    pd.DataFrame({"Year": [2000], TARGET: [1200]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_load_dataset_normalizes_header_case(tmp_path):
    path = tmp_path / "uppercase.csv"
    sample_frame().rename(
        columns={"area": "Area", "item": "Item", "year": "Year"}
    ).to_csv(path, index=False)

    frame = load_dataset(path)

    assert set(FEATURES + [TARGET]).issubset(frame.columns)
    assert {"Area", "Item", "Year"}.isdisjoint(frame.columns)


def test_time_split_holds_out_latest_years():
    frame = sample_frame()

    training, testing = split_by_year(frame, holdout_years=3)

    assert set(testing["year"].unique()) == {2005, 2006, 2007}
    assert max(training["year"]) < min(testing["year"])


def test_time_split_requires_training_years():
    with pytest.raises(ValueError, match="distinct years"):
        split_by_year(sample_frame(years=range(2000, 2003)), holdout_years=3)


def test_find_dataset_reports_clear_setup_guidance(tmp_path, monkeypatch):
    monkeypatch.setattr("AgriYield.train_model.ROOT", tmp_path)

    with pytest.raises(FileNotFoundError, match="10.5281/zenodo.18761663"):
        find_dataset()

    not_found = tmp_path / "not-found.csv"
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        find_dataset(not_found)


def test_training_saves_pipeline_and_temporal_test_metadata(tmp_path):
    dataset = tmp_path / "yield.csv"
    frame = sample_frame()
    frame.to_csv(dataset, index=False)
    output = tmp_path / "models"

    metadata = train_model(
        dataset,
        output_dir=output,
        holdout_years=3,
        n_estimators=(20,),
        max_depths=(None,),
        min_samples_leaf_values=(1,),
    )

    assert set(metadata["experiment"]["holdout_years"]) == {2005, 2006, 2007}
    assert metadata["dataset"]["target"] == TARGET
    assert set(metadata["input_options"]["areas"]) == {"Country A", "Country B"}
    assert set(metadata["input_options"]["crops"]) == {"Wheat", "Maize"}
    assert metadata["experiment"]["test_metrics"]["rmse_hg_per_ha"] >= 0
    assert metadata["experiment"]["baseline_test_metrics"]["mae_hg_per_ha"] >= 0
    assert (output / "agriyield_final_model.joblib").is_file()
    assert json.loads((output / "agriyield_metadata.json").read_text()) == metadata

    model = joblib.load(output / "agriyield_final_model.joblib")
    prediction = model.predict(frame[FEATURES].head(1))
    assert np.isfinite(prediction).all()
