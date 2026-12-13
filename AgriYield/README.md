# AgriYield Intelligence

An exploratory crop-yield regression and agricultural-pattern analysis project. The training workflow predicts the historical `hg/ha_yield` target from area, crop, year, rainfall, pesticide use, and average temperature. A separate Streamlit dashboard explores clusters in selected numeric features.

> **Scope:** This is an educational prototype using observational, merged historical data. Predictions are not farm-level guarantees, causal conclusions, or agronomic advice.

## Data source

The notebook documents the “Dataset for Crop Yield Prediction” on Zenodo, DOI [10.5281/zenodo.18761663](https://doi.org/10.5281/zenodo.18761663), with source data attributed there to FAOSTAT and a referenced Kaggle crop-yield dataset. Before using the data publicly, review the Zenodo record for its actual license, attribution requirements, and provenance. The dataset is not included in this repository.

Download the documented merged CSV only if its terms allow your use, and place it here:

```text
data/df_yield_merged.csv
```

The training script also accepts `data/yield_df.csv` or a path supplied with `--data`. Column names are case-insensitive. The CSV must include `Area`, `Item`, `Year`, `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`, and `hg/ha_yield`.

## Train the model

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment for your operating system, then install dependencies and train:

```bash
python -m pip install -r AgriYield/requirements.txt
python AgriYield/train_model.py
```

To specify another local dataset:

```bash
python AgriYield/train_model.py --data /path/to/df_yield_merged.csv
```

The script holds out the latest three distinct years, performs grouped cross-validation by year on the earlier training period, selects Random Forest hyperparameters using CV RMSE, and compares final held-out metrics against a mean-prediction baseline. Preprocessing is inside the fitted pipeline. The model and metadata are generated under `AgriYield/models/`; they are ignored by Git and should be regenerated locally.

Metadata records the dataset hash, training and holdout years, model parameters, scikit-learn version, test and baseline MAE/RMSE/R², and supported app input ranges. Results depend on the exact dataset version and should not be quoted without a reproducible run.

## Run the prediction app

After training:

```bash
streamlit run AgriYield/app.py
```

The app loads the saved model and metadata relative to its own file path, so it can be launched from the repository root or another working directory. Inputs are limited to training-data ranges except for year; years beyond the training period are flagged as extrapolations.

## Run the clustering dashboard

With the same dataset available under `data/`:

```bash
streamlit run AgriYield/clustering_app.py
```

The clustering dashboard standardizes the selected numeric columns, fits K-Means, and uses PCA for a two-dimensional visualization. Cluster labels are exploratory groupings, not validated crop categories.

## Tests

```bash
python -m pip install pytest
python -m pytest AgriYield/tests
```

Tests use small synthetic fixtures and do not require downloading the agricultural dataset.

## Limitations and responsible interpretation

- Confirm dataset licensing and sources before publishing data or deploying the app.
- The target combines observations across different places and crops; aggregate test scores may hide poor performance for particular crops, regions, or years.
- Time-aware evaluation is more relevant than random splitting for a future-year use case, but does not guarantee future generalization.
- Rainfall, pesticide use, and temperature are observational inputs; the fitted model does not estimate causal effects.
- Inspect errors by crop, area, and year before presenting the model as useful for any specific decision.
