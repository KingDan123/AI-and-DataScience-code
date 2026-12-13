# Credit Card Fraud Classification

An experimental, reproducible binary-classification project comparing a class-weighted logistic-regression pipeline and a class-weighted Random Forest. It selects a model using cross-validated average precision, chooses a classification threshold on a validation split, and reports final metrics on a separate held-out test split.

> **Important:** This is a learning project, not a financial decision system. Dataset provenance is not documented in this repository: no source, license, collection process, or evidence that these are real transactions is provided. Treat the data as synthetic or unverified educational data; do not describe it as real card transactions or the experiment as real-world fraud detection. Before public portfolio use, add a verifiable source and license or replace it with a clearly documented, appropriately licensed dataset.

## Dataset

By default, the script reads `../data/credit_card_fraud_10k.csv` from the repository root. The CSV is expected to contain a binary `is_fraud` target column. `transaction_id`, when present, is excluded from model features because it is an identifier.

The script records the dataset SHA-256, row counts, feature names, split configuration, library version, selected model, validation-selected threshold, and test/baseline metrics in `artifacts/results.json`. Do not publish private or licensed data. If the dataset cannot be redistributed, provide documented acquisition instructions instead of committing it.

## Run locally

Use Python 3.10 or later:

```bash
python -m venv .venv
```

Activate the environment for your operating system, then run:

```bash
python -m pip install -r Fraud_Detection/requirements.txt
python Fraud_Detection/train.py
```

Use a different permitted dataset with:

```bash
python Fraud_Detection/train.py --data /path/to/transactions.csv
```

To run tests:

```bash
python -m pytest Fraud_Detection/tests
```

The model and result files are generated under `Fraud_Detection/artifacts/` and are intentionally not committed.

## Method

1. Split rows into stratified train, validation, and test sets (60/20/20) with a fixed seed.
2. Fit imputers, scaling, and one-hot encoding inside each cross-validation fold to avoid preprocessing leakage.
3. Compare logistic regression and Random Forest using stratified cross-validation and average precision.
4. Choose the F1-maximizing threshold using validation predictions only.
5. Evaluate the selected model once on the held-out test set, alongside a prior-probability dummy baseline.

Metrics include accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision, the confusion matrix, and positive-class support. Accuracy alone is misleading for imbalanced classification. Threshold choice should reflect the relative cost of missed fraud and false alerts; the validation-F1 threshold is a demonstration, not a business-optimal policy.

## Reproducibility snapshot

The pipeline was run on the checked-in 10,000-row CSV with scikit-learn 1.10.0. It selected Random Forest using training cross-validation and reported test average precision 0.978, precision 0.966, recall 0.933, and F1 0.949 at the validation-selected threshold. The test split contained 30 positive rows (28 true positives, 2 false negatives, and 1 false positive).

These are a single run's results on unverified educational data, not independently verified real-world performance. The near-perfect validation scores and high test scores make confirming the dataset's origin and label-generation process especially important. Do not put these metrics on a CV as evidence of real-world effectiveness until the dataset provenance is established and the experiment is independently reviewed.

## Limitations and responsible interpretation

- Confirm the dataset source, license, and attribution before making public performance claims; otherwise replace it or clearly retain the synthetic/unverified-data label.
- A random stratified split assumes transactions are independent and similarly distributed. For time-dependent data, use a chronological split and evaluate drift.
- The dataset has only 151 positive examples in the checked version, so test metrics have substantial uncertainty.
- Do not use the generated model for real payment, credit, or account decisions.

## Next steps

- Document the source and license of the data, or replace it with a clearly labeled synthetic educational dataset.
- Compare against a simple, leakage-safe baseline and report results from a clean run.
- Add confidence intervals, error analysis, calibration checks, and cost-based threshold analysis.
- If an interactive demo is added, label it as illustrative and do not process real cardholder information.
