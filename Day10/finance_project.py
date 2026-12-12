# ============================================================
# CREDIT CARD FRAUD DETECTION
# UNIVERSAL MACHINE LEARNING MASTER PIPELINE
# ============================================================
#
# Problem:
#   Binary Classification
#
# Target:
#   is_fraud
#
# Framework:
#   Scikit-Learn
#
# Pipeline:
#   Phase 1-3 -> Data Profiling & EDA
#   Phase 4   -> Preprocessing & Leakage Prevention
#   Phase 5   -> Baseline Models
#   Phase 6   -> Cross Validation & Hyperparameter Tuning
#   Phase 7   -> Final Evaluation, Interpretation & Serialization
#
# ============================================================


# ============================================================
# 0. IMPORT LIBRARIES
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

from sklearn.inspection import permutation_importance


warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

N_SPLITS = 5

# ------------------------------------------------------------
# Change this path if your CSV has another name/location.
# ------------------------------------------------------------

DATA_PATH = r"./data/credit_card_fraud_10k.csv"

# Example Windows path:
#
# DATA_PATH = r"C:\Users\YourName\Downloads\credit_card_fraud_10k.csv"
#
# Example Colab:
#
# DATA_PATH = "/content/credit_card_fraud_10k.csv"


OUTPUT_DIR = "fraud_ml_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n")
print("=" * 90)
print("CREDIT CARD FRAUD DETECTION")
print("UNIVERSAL MACHINE LEARNING MASTER PIPELINE")
print("=" * 90)


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("\nDataset successfully loaded.")

print(f"Rows    : {df.shape[0]:,}")
print(f"Columns : {df.shape[1]:,}")


# ============================================================
# PHASE 1
# DATASET PROFILING
# ============================================================

print("\n")
print("=" * 90)
print("PHASE 1 — DATASET PROFILING")
print("=" * 90)


# ------------------------------------------------------------
# Shape
# ------------------------------------------------------------

print("\nDataset Shape:")
print(df.shape)


# ------------------------------------------------------------
# First rows
# ------------------------------------------------------------

print("\nFirst 10 Rows:")

print(
    df.head(10).to_string(index=False)
)


# ------------------------------------------------------------
# Last rows
# ------------------------------------------------------------

print("\nLast 5 Rows:")

print(
    df.tail().to_string(index=False)
)


# ------------------------------------------------------------
# info()
# ------------------------------------------------------------

print("\n")
print("-" * 90)
print("DATASET INFO")
print("-" * 90)

df.info()


# ============================================================
# PHASE 2
# STRUCTURAL AUDIT
# ============================================================

print("\n")
print("=" * 90)
print("PHASE 2 — STRUCTURAL AUDIT")
print("=" * 90)


# ------------------------------------------------------------
# Data types
# ------------------------------------------------------------

print("\nData Types:")

print(df.dtypes)


# ------------------------------------------------------------
# Missing values
# ------------------------------------------------------------

missing = df.isnull().sum()

missing_percentage = (
    df.isnull().mean() * 100
)

missing_report = pd.DataFrame({
    "column": df.columns,
    "missing_count": missing.values,
    "missing_percentage": missing_percentage.values
})

print("\nMissing Value Report:")

print(
    missing_report.to_string(index=False)
)


# ------------------------------------------------------------
# Duplicate rows
# ------------------------------------------------------------

duplicate_count = df.duplicated().sum()

print("\nDuplicate Rows:")

print(duplicate_count)


# ------------------------------------------------------------
# Unique values
# ------------------------------------------------------------

unique_report = pd.DataFrame({
    "column": df.columns,
    "unique_values": [
        df[column].nunique(dropna=True)
        for column in df.columns
    ]
})

print("\nUnique Value Report:")

print(
    unique_report.to_string(index=False)
)


# ------------------------------------------------------------
# Statistical description
# ------------------------------------------------------------

print("\n")
print("-" * 90)
print("DESCRIPTIVE STATISTICS")
print("-" * 90)

print(
    df.describe(include="all").T
)


# ============================================================
# PHASE 3
# TARGET / CLASS BALANCE / EDA
# ============================================================

print("\n")
print("=" * 90)
print("PHASE 3 — TARGET ANALYSIS & EXPLORATORY DATA ANALYSIS")
print("=" * 90)


TARGET = "is_fraud"


# ------------------------------------------------------------
# Target validation
# ------------------------------------------------------------

if TARGET not in df.columns:

    raise ValueError(
        f"Target column '{TARGET}' was not found."
    )


# ------------------------------------------------------------
# Target distribution
# ------------------------------------------------------------

target_counts = (
    df[TARGET]
    .value_counts()
    .sort_index()
)

target_percentages = (
    df[TARGET]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)


print("\nTarget Counts:")

print(target_counts)


print("\nTarget Percentages:")

print(
    target_percentages.round(2)
)


# ------------------------------------------------------------
# Fraud prevalence
# ------------------------------------------------------------

fraud_rate = df[TARGET].mean()

print("\nFraud prevalence:")

print(
    f"{fraud_rate:.4%}"
)


# ------------------------------------------------------------
# CLASS DISTRIBUTION PLOT
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Legitimate", "Fraud"],
    [
        target_counts.get(0, 0),
        target_counts.get(1, 0)
    ]
)

plt.title(
    "Class Distribution"
)

plt.xlabel(
    "Transaction Class"
)

plt.ylabel(
    "Number of Transactions"
)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "01_class_distribution.png"
    ),
    dpi=200
)

plt.show()


# ============================================================
# DATA DICTIONARY
# ============================================================

print("\n")
print("-" * 90)
print("DATA DICTIONARY")
print("-" * 90)


data_dictionary = []

for column in df.columns:

    if column == "transaction_id":

        role = "Identifier"

    elif column == TARGET:

        role = "Target"

    elif df[column].dtype == "object":

        role = "Categorical Feature"

    else:

        role = "Numerical Feature"


    data_dictionary.append({

        "feature": column,

        "dtype": str(
            df[column].dtype
        ),

        "missing": int(
            df[column].isnull().sum()
        ),

        "unique_values": int(
            df[column].nunique()
        ),

        "role": role,

        "mean": (
            df[column].mean()
            if pd.api.types.is_numeric_dtype(df[column])
            else np.nan
        ),

        "min": (
            df[column].min()
            if pd.api.types.is_numeric_dtype(df[column])
            else np.nan
        ),

        "max": (
            df[column].max()
            if pd.api.types.is_numeric_dtype(df[column])
            else np.nan
        )

    })


data_dictionary = pd.DataFrame(
    data_dictionary
)


print(
    data_dictionary.to_string(
        index=False
    )
)


data_dictionary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "data_dictionary.csv"
    ),
    index=False
)


# ============================================================
# NUMERICAL FEATURES
# ============================================================

numeric_columns = (
    df.select_dtypes(
        include=np.number
    )
    .columns
    .tolist()
)


# Remove identifier and target

numeric_features_for_eda = [
    column
    for column in numeric_columns
    if column not in [
        "transaction_id",
        TARGET
    ]
]


print("\nNumerical features:")

print(
    numeric_features_for_eda
)


# ============================================================
# NUMERICAL DISTRIBUTIONS
# ============================================================

for column in numeric_features_for_eda:

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        df[column].dropna(),
        bins=30
    )

    plt.title(
        f"Distribution of {column}"
    )

    plt.xlabel(
        column
    )

    plt.ylabel(
        "Frequency"
    )

    plt.tight_layout()

    filename = (
        f"distribution_{column}.png"
    )

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            filename
        ),
        dpi=200
    )

    plt.show()


# ============================================================
# CORRELATION MATRIX
# ============================================================

correlation_columns = [
    column
    for column in numeric_columns
]

correlation_matrix = (
    df[correlation_columns]
    .corr()
)


plt.figure(
    figsize=(11, 8)
)

plt.imshow(
    correlation_matrix,
    aspect="auto"
)

plt.colorbar(
    label="Correlation"
)

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=60,
    ha="right"
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title(
    "Numeric Feature Correlation Matrix"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "02_correlation_matrix.png"
    ),
    dpi=200
)

plt.show()


# ============================================================
# AMOUNT ANALYSIS
# ============================================================

if "amount" in df.columns:

    plt.figure(
        figsize=(9, 5)
    )

    plt.hist(
        df.loc[
            df[TARGET] == 0,
            "amount"
        ],
        bins=40,
        alpha=0.65,
        label="Legitimate"
    )

    plt.hist(
        df.loc[
            df[TARGET] == 1,
            "amount"
        ],
        bins=40,
        alpha=0.65,
        label="Fraud"
    )

    plt.title(
        "Transaction Amount Distribution by Fraud Class"
    )

    plt.xlabel(
        "Transaction Amount"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "03_amount_by_class.png"
        ),
        dpi=200
    )

    plt.show()


# ============================================================
# FRAUD RATE BY TRANSACTION HOUR
# ============================================================

if "transaction_hour" in df.columns:

    hourly_fraud_rate = (
        df.groupby(
            "transaction_hour"
        )[TARGET]
        .mean()
    )

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(
        hourly_fraud_rate.index,
        hourly_fraud_rate.values,
        marker="o"
    )

    plt.title(
        "Fraud Rate by Transaction Hour"
    )

    plt.xlabel(
        "Transaction Hour"
    )

    plt.ylabel(
        "Fraud Rate"
    )

    plt.xticks(
        range(24)
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "04_fraud_rate_by_hour.png"
        ),
        dpi=200
    )

    plt.show()


# ============================================================
# FRAUD RATE BY CATEGORICAL VARIABLES
# ============================================================

categorical_eda_features = [
    "merchant_category",
    "foreign_transaction",
    "location_mismatch"
]


for column in categorical_eda_features:

    if column not in df.columns:

        continue


    fraud_rates = (
        df.groupby(column)[TARGET]
        .mean()
        .sort_values(
            ascending=False
        )
    )


    plt.figure(
        figsize=(9, 5)
    )

    plt.bar(
        fraud_rates.index.astype(str),
        fraud_rates.values
    )

    plt.title(
        f"Fraud Rate by {column}"
    )

    plt.xlabel(
        column
    )

    plt.ylabel(
        "Fraud Rate"
    )

    plt.xticks(
        rotation=35,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"05_fraud_rate_{column}.png"
        ),
        dpi=200
    )

    plt.show()


# ============================================================
# PHASE 4
# FEATURE ENGINEERING
# ============================================================

print("\n")
print("=" * 90)
print("PHASE 4 — FEATURE ENGINEERING")
print("=" * 90)


data = df.copy()


# ============================================================
# AMOUNT FEATURE ENGINEERING
# ============================================================

if "amount" in data.columns:

    # Log transformation reduces the influence
    # of extremely large transactions.

    data["amount_log1p"] = (
        np.log1p(
            data["amount"]
        )
    )


# ============================================================
# TEMPORAL FEATURE ENGINEERING
# ============================================================

if "transaction_hour" in data.columns:

    # Cyclic encoding:
    #
    # hour 23 and hour 0 are close in time.
    #
    # Normal numerical encoding would incorrectly
    # treat them as very far apart.

    data["hour_sin"] = (
        np.sin(
            2 * np.pi *
            data["transaction_hour"] / 24
        )
    )

    data["hour_cos"] = (
        np.cos(
            2 * np.pi *
            data["transaction_hour"] / 24
        )
    )


# ============================================================
# RISK FLAG
# ============================================================

if (
    "foreign_transaction" in data.columns
    and
    "location_mismatch" in data.columns
):

    data["risk_flags"] = (
        data["foreign_transaction"]
        +
        data["location_mismatch"]
    )


# ============================================================
# AMOUNT × VELOCITY INTERACTION
# ============================================================

if (
    "amount_log1p" in data.columns
    and
    "velocity_last_24h" in data.columns
):

    data["amount_x_velocity"] = (
        data["amount_log1p"]
        *
        (
            1
            +
            data["velocity_last_24h"]
        )
    )


print("\nEngineered Features:")

engineered_features = [
    column
    for column in data.columns
    if column not in df.columns
]

print(
    engineered_features
)


# ============================================================
# DEFINE FEATURES
# ============================================================

FEATURES = [

    "amount",

    "amount_log1p",

    "transaction_hour",

    "hour_sin",

    "hour_cos",

    "merchant_category",

    "foreign_transaction",

    "location_mismatch",

    "risk_flags",

    "device_trust_score",

    "velocity_last_24h",

    "amount_x_velocity",

    "cardholder_age"

]


# Make sure only existing columns are selected

FEATURES = [
    column
    for column in FEATURES
    if column in data.columns
]


X = data[FEATURES].copy()

y = data[TARGET].copy()


print("\nFinal feature matrix:")

print(
    X.shape
)


print("\nTarget:")

print(
    y.shape
)


# ============================================================
# WHY TRANSACTION_ID IS EXCLUDED
# ============================================================

print("\n")
print("transaction_id was excluded from X.")

print(
    """
Reason:
transaction_id is an identifier rather than a behavioral
transaction feature. Including it can allow the model to
learn accidental ordering or dataset-specific patterns.
"""
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\n")
print("-" * 90)
print("STRATIFIED TRAIN / TEST SPLIT")
print("-" * 90)


X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=TEST_SIZE,

    stratify=y,

    random_state=RANDOM_STATE

)


print(
    f"Training rows : {len(X_train):,}"
)

print(
    f"Testing rows  : {len(X_test):,}"
)

print(
    f"Training fraud rate : {y_train.mean():.4%}"
)

print(
    f"Testing fraud rate  : {y_test.mean():.4%}"
)


# ============================================================
# PREPROCESSING
# ============================================================

numeric_features = [
    column
    for column in FEATURES
    if column != "merchant_category"
]


categorical_features = []


if "merchant_category" in FEATURES:

    categorical_features.append(
        "merchant_category"
    )


# ------------------------------------------------------------
# Numeric pipeline
# ------------------------------------------------------------

numeric_pipeline = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "scaler",

        StandardScaler()
    )

])


# ------------------------------------------------------------
# Categorical pipeline
# ------------------------------------------------------------

categorical_pipeline = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="most_frequent"
        )
    ),

    (
        "onehot",

        OneHotEncoder(
            handle_unknown="ignore"
        )
    )

])


# ------------------------------------------------------------
# Combined preprocessing
# ------------------------------------------------------------

preprocessor = ColumnTransformer([

    (
        "numeric",

        numeric_pipeline,

        numeric_features
    ),

    (
        "categorical",

        categorical_pipeline,

        categorical_features
    )

])


# ============================================================
# PHASE 5
# ZERO MODEL BASELINE
# ============================================================

print("\n")
print("=" * 90)
print("PHASE 5 — ZERO MODEL BASELINE")
print("=" * 90)


# ------------------------------------------------------------
# Zero model:
# Always predict legitimate transaction.
# ------------------------------------------------------------

zero_predictions = np.zeros(
    len(y_test),
    dtype=int
)


zero_probabilities = np.zeros(
    len(y_test),
    dtype=float
)


zero_accuracy = accuracy_score(
    y_test,
    zero_predictions
)


zero_balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        zero_predictions
    )
)


zero_precision = precision_score(
    y_test,
    zero_predictions,
    zero_division=0
)


zero_recall = recall_score(
    y_test,
    zero_predictions,
    zero_division=0
)


zero_f1 = f1_score(
    y_test,
    zero_predictions,
    zero_division=0
)


zero_roc_auc = roc_auc_score(
    y_test,
    zero_probabilities
)


zero_pr_auc = average_precision_score(
    y_test,
    zero_probabilities
)


zero_results = {

    "model":
    "Zero Model",

    "accuracy":
    zero_accuracy,

    "balanced_accuracy":
    zero_balanced_accuracy,

    "precision":
    zero_precision,

    "recall":
    zero_recall,

    "f1":
    zero_f1,

    "roc_auc":
    zero_roc_auc,

    "pr_auc":
    zero_pr_auc

}


print(
    pd.DataFrame(
        [zero_results]
    ).round(4)
)


# ============================================================
# BASELINE LOGISTIC REGRESSION
# ============================================================

print("\n")
print("-" * 90)
print("BASELINE LOGISTIC REGRESSION")
print("-" * 90)


logistic_pipeline = Pipeline([

    (
        "preprocessing",

        preprocessor
    ),

    (
        "classifier",

        LogisticRegression(

            max_iter=2000,

            class_weight="balanced",

            random_state=RANDOM_STATE

        )
    )

])


logistic_pipeline.fit(
    X_train,
    y_train
)


logistic_predictions = (
    logistic_pipeline.predict(
        X_test
    )
)


logistic_probabilities = (
    logistic_pipeline.predict_proba(
        X_test
    )[:, 1]
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model_name,
    y_true,
    predictions,
    probabilities
):

    return {

        "model":
        model_name,

        "accuracy":
        accuracy_score(
            y_true,
            predictions
        ),

        "balanced_accuracy":
        balanced_accuracy_score(
            y_true,
            predictions
        ),

        "precision":
        precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "recall":
        recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "f1":
        f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "roc_auc":
        roc_auc_score(
            y_true,
            probabilities
        ),

        "pr_auc":
        average_precision_score(
            y_true,
            probabilities
        )

    }


logistic_results = evaluate_model(

    "Logistic Regression",

    y_test,

    logistic_predictions,

    logistic_probabilities

)


print(
    pd.DataFrame(
        [logistic_results]
    ).round(4)
)


# ============================================================
# BASELINE RANDOM FOREST
# ============================================================

print("\n")
print("-" * 90)
print("BASELINE RANDOM FOREST")
print("-" * 90)


random_forest_pipeline = Pipeline([

    (
        "preprocessing",

        preprocessor
    ),

    (
        "classifier",

        RandomForestClassifier(

            n_estimators=300,

            class_weight="balanced",

            random_state=RANDOM_STATE,

            n_jobs=-1

        )
    )

])


random_forest_pipeline.fit(
    X_train,
    y_train
)


rf_predictions = (
    random_forest_pipeline.predict(
        X_test
    )
)


rf_probabilities = (
    random_forest_pipeline.predict_proba(
        X_test
    )[:, 1]
)


rf_results = evaluate_model(

    "Random Forest",

    y_test,

    rf_predictions,

    rf_probabilities

)


print(
    pd.DataFrame(
        [rf_results]
    ).round(4)
)


# ============================================================
# BASELINE COMPARISON
# ============================================================

baseline_results = pd.DataFrame([

    zero_results,

    logistic_results,

    rf_results

])


print("\n")
print("BASELINE MODEL COMPARISON")

print(
    baseline_results.round(4)
    .to_string(index=False)
)


baseline_results.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "baseline_results.csv"
    ),

    index=False

)


# ============================================================
# PHASE 6
# STRATIFIED K-FOLD CROSS VALIDATION
# ============================================================

print("\n")
print("=" * 90)
print("PHASE 6 — STRATIFIED K-FOLD CROSS-VALIDATION")
print("=" * 90)


cv = StratifiedKFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=RANDOM_STATE

)


scoring = {

    "accuracy":
    "accuracy",

    "balanced_accuracy":
    "balanced_accuracy",

    "precision":
    "precision",

    "recall":
    "recall",

    "f1":
    "f1",

    "roc_auc":
    "roc_auc",

    "pr_auc":
    "average_precision"

}


# ============================================================
# LOGISTIC REGRESSION CV
# ============================================================

logistic_cv_scores = cross_validate(

    logistic_pipeline,

    X_train,

    y_train,

    cv=cv,

    scoring=scoring,

    n_jobs=-1

)


print("\nLogistic Regression 5-Fold CV:")

for metric in scoring:

    values = logistic_cv_scores[
        f"test_{metric}"
    ]

    print(

        f"{metric:20s}: "
        f"{values.mean():.4f} "
        f"+/- "
        f"{values.std():.4f}"

    )


# ============================================================
# RANDOM FOREST CV
# ============================================================

rf_cv_scores = cross_validate(

    random_forest_pipeline,

    X_train,

    y_train,

    cv=cv,

    scoring=scoring,

    n_jobs=-1

)


print("\nRandom Forest 5-Fold CV:")

for metric in scoring:

    values = rf_cv_scores[
        f"test_{metric}"
    ]

    print(

        f"{metric:20s}: "
        f"{values.mean():.4f} "
        f"+/- "
        f"{values.std():.4f}"

    )


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

print("\n")
print("-" * 90)
print("HYPERPARAMETER TUNING")
print("-" * 90)


# ============================================================
# LOGISTIC REGRESSION GRID
# ============================================================

logistic_parameter_grid = {

    "classifier__C":

    [
        0.01,
        0.1,
        1,
        10,
        100
    ]

}


logistic_search = GridSearchCV(

    estimator=logistic_pipeline,

    param_grid=logistic_parameter_grid,

    scoring="average_precision",

    cv=cv,

    n_jobs=-1,

    refit=True

)


logistic_search.fit(
    X_train,
    y_train
)


print(
    "\nBest Logistic Regression parameters:"
)

print(
    logistic_search.best_params_
)


print(
    "Best Logistic CV PR-AUC:",
    round(
        logistic_search.best_score_,
        4
    )
)


# ============================================================
# RANDOM FOREST SEARCH
# ============================================================

random_forest_parameter_distribution = {

    "classifier__n_estimators":

    [
        100,
        200,
        300,
        400
    ],

    "classifier__max_depth":

    [
        None,
        5,
        8,
        12,
        16
    ],

    "classifier__min_samples_leaf":

    [
        1,
        2,
        3,
        5
    ],

    "classifier__max_features":

    [
        "sqrt",
        "log2"
    ]

}


# RandomizedSearchCV is used instead of an enormous
# Cartesian GridSearch to make the pipeline practical.

random_forest_search = RandomizedSearchCV(

    estimator=random_forest_pipeline,

    param_distributions=
    random_forest_parameter_distribution,

    n_iter=12,

    scoring="average_precision",

    cv=cv,

    random_state=RANDOM_STATE,

    n_jobs=-1,

    refit=True

)


random_forest_search.fit(
    X_train,
    y_train
)


print(
    "\nBest Random Forest parameters:"
)

print(
    random_forest_search.best_params_
)


print(
    "Best Random Forest CV PR-AUC:",
    round(
        random_forest_search.best_score_,
        4
    )
)


# ============================================================
# TUNED MODEL EVALUATION
# ============================================================

tuned_logistic = (
    logistic_search.best_estimator_
)


tuned_random_forest = (
    random_forest_search.best_estimator_
)


tuned_logistic_predictions = (
    tuned_logistic.predict(
        X_test
    )
)


tuned_logistic_probabilities = (
    tuned_logistic.predict_proba(
        X_test
    )[:, 1]
)


tuned_rf_predictions = (
    tuned_random_forest.predict(
        X_test
    )
)


tuned_rf_probabilities = (
    tuned_random_forest.predict_proba(
        X_test
    )[:, 1]
)


tuned_logistic_results = evaluate_model(

    "Tuned Logistic Regression",

    y_test,

    tuned_logistic_predictions,

    tuned_logistic_probabilities

)


tuned_rf_results = evaluate_model(

    "Tuned Random Forest",

    y_test,

    tuned_rf_predictions,

    tuned_rf_probabilities

)


tuned_results = pd.DataFrame([

    tuned_logistic_results,

    tuned_rf_results

])


print("\n")
print("TUNED MODEL RESULTS")

print(
    tuned_results.round(4)
    .to_string(index=False)
)


tuned_results.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "tuned_results.csv"
    ),

    index=False

)


# ============================================================
# SELECT BEST MODEL
# ============================================================

best_result = (
    tuned_results
    .sort_values(
        "pr_auc",
        ascending=False
    )
    .iloc[0]
)


best_model_name = (
    best_result["model"]
)


if best_model_name == "Tuned Logistic Regression":

    best_model = tuned_logistic

    best_predictions = (
        tuned_logistic_predictions
    )

    best_probabilities = (
        tuned_logistic_probabilities
    )

else:

    best_model = tuned_random_forest

    best_predictions = (
        tuned_rf_predictions
    )

    best_probabilities = (
        tuned_rf_probabilities
    )


print("\n")
print("=" * 90)

print(
    "BEST MODEL:"
)

print(
    best_model_name
)

print("=" * 90)


# ============================================================
# PHASE 7
# FINAL EVALUATION
# ============================================================

print("\n")
print("=" * 90)
print("PHASE 7 — FINAL MODEL EVALUATION")
print("=" * 90)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(

    classification_report(

        y_test,

        best_predictions,

        digits=4

    )

)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    best_predictions

)


print("\nConfusion Matrix:")

print(cm)


plt.figure(
    figsize=(7, 6)
)

plt.imshow(
    cm,
    aspect="auto"
)

plt.colorbar()

plt.xticks(

    [0, 1],

    [
        "Predicted Legitimate",
        "Predicted Fraud"
    ]

)

plt.yticks(

    [0, 1],

    [
        "Actual Legitimate",
        "Actual Fraud"
    ]

)

plt.title(
    f"Confusion Matrix — {best_model_name}"
)


for i in range(2):

    for j in range(2):

        plt.text(

            j,

            i,

            cm[i, j],

            ha="center",

            va="center",

            fontsize=14

        )


plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "06_confusion_matrix.png"
    ),

    dpi=200

)


plt.show()


# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(

    y_test,

    best_probabilities

)


roc_auc = roc_auc_score(

    y_test,

    best_probabilities

)


plt.figure(
    figsize=(8, 6)
)


plt.plot(

    fpr,

    tpr,

    label=f"ROC-AUC = {roc_auc:.4f}"

)


plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    label="Random Classifier"

)


plt.xlabel(
    "False Positive Rate"
)


plt.ylabel(
    "True Positive Rate"
)


plt.title(
    f"ROC Curve — {best_model_name}"
)


plt.legend()


plt.grid(
    alpha=0.25
)


plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "07_roc_curve.png"
    ),

    dpi=200

)


plt.show()


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

precision, recall, pr_thresholds = (
    precision_recall_curve(

        y_test,

        best_probabilities

    )
)


pr_auc = average_precision_score(

    y_test,

    best_probabilities

)


plt.figure(
    figsize=(8, 6)
)


plt.plot(

    recall,

    precision,

    label=f"PR-AUC = {pr_auc:.4f}"

)


plt.axhline(

    fraud_rate,

    linestyle="--",

    label=(
        f"Fraud prevalence = "
        f"{fraud_rate:.4f}"
    )

)


plt.xlabel(
    "Recall"
)


plt.ylabel(
    "Precision"
)


plt.title(
    f"Precision-Recall Curve — {best_model_name}"
)


plt.legend()


plt.grid(
    alpha=0.25
)


plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "08_precision_recall_curve.png"
    ),

    dpi=200

)


plt.show()


# ============================================================
# PREDICTED PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(9, 5)
)


plt.hist(

    best_probabilities[
        y_test.to_numpy() == 0
    ],

    bins=40,

    alpha=0.65,

    label="Legitimate"

)


plt.hist(

    best_probabilities[
        y_test.to_numpy() == 1
    ],

    bins=40,

    alpha=0.65,

    label="Fraud"

)


plt.xlabel(
    "Predicted Fraud Probability"
)


plt.ylabel(
    "Number of Transactions"
)


plt.title(
    "Predicted Probability Distribution"
)


plt.legend()


plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "09_probability_distribution.png"
    ),

    dpi=200

)


plt.show()


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print("\n")
print("=" * 90)
print("DECISION THRESHOLD ANALYSIS")
print("=" * 90)


thresholds = np.arange(

    0.05,

    0.96,

    0.05

)


threshold_results = []


for threshold in thresholds:

    predictions = (
        best_probabilities >= threshold
    ).astype(int)


    threshold_results.append({

        "threshold":
        threshold,

        "precision":
        precision_score(

            y_test,

            predictions,

            zero_division=0

        ),

        "recall":
        recall_score(

            y_test,

            predictions,

            zero_division=0

        ),

        "f1":
        f1_score(

            y_test,

            predictions,

            zero_division=0

        )

    })


threshold_results = pd.DataFrame(
    threshold_results
)


print(
    threshold_results.round(4)
    .to_string(index=False)
)


threshold_results.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "threshold_analysis.csv"
    ),

    index=False

)


# ============================================================
# THRESHOLD VISUALIZATION
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.plot(

    threshold_results["threshold"],

    threshold_results["precision"],

    marker="o",

    label="Precision"

)


plt.plot(

    threshold_results["threshold"],

    threshold_results["recall"],

    marker="o",

    label="Recall"

)


plt.plot(

    threshold_results["threshold"],

    threshold_results["f1"],

    marker="o",

    label="F1"

)


plt.xlabel(
    "Classification Threshold"
)


plt.ylabel(
    "Score"
)


plt.title(
    "Precision / Recall / F1 by Decision Threshold"
)


plt.legend()


plt.grid(
    alpha=0.25
)


plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "10_threshold_analysis.png"
    ),

    dpi=200

)


plt.show()


# ============================================================
# BEST F1 THRESHOLD
# ============================================================

best_threshold_row = (
    threshold_results
    .loc[
        threshold_results["f1"].idxmax()
    ]
)


best_threshold = (
    best_threshold_row["threshold"]
)


print("\nBest threshold according to F1:")

print(
    best_threshold
)


# ============================================================
# FINAL THRESHOLD-BASED PREDICTIONS
# ============================================================

optimized_predictions = (

    best_probabilities >= best_threshold

).astype(int)


optimized_precision = precision_score(

    y_test,

    optimized_predictions,

    zero_division=0

)


optimized_recall = recall_score(

    y_test,

    optimized_predictions,

    zero_division=0

)


optimized_f1 = f1_score(

    y_test,

    optimized_predictions,

    zero_division=0

)


print("\nOptimized threshold results:")

print(

    f"Threshold : {best_threshold:.2f}"

)

print(

    f"Precision : {optimized_precision:.4f}"

)

print(

    f"Recall    : {optimized_recall:.4f}"

)

print(

    f"F1        : {optimized_f1:.4f}"

)


# ============================================================
# MODEL PERFORMANCE VISUALIZATION
# ============================================================

final_metrics = {

    "Accuracy":
    accuracy_score(
        y_test,
        best_predictions
    ),

    "Balanced Accuracy":
    balanced_accuracy_score(
        y_test,
        best_predictions
    ),

    "Precision":
    precision_score(
        y_test,
        best_predictions,
        zero_division=0
    ),

    "Recall":
    recall_score(
        y_test,
        best_predictions,
        zero_division=0
    ),

    "F1":
    f1_score(
        y_test,
        best_predictions,
        zero_division=0
    ),

    "ROC-AUC":
    roc_auc_score(
        y_test,
        best_probabilities
    ),

    "PR-AUC":
    average_precision_score(
        y_test,
        best_probabilities
    )

}


final_metrics_df = pd.DataFrame({

    "metric":
    list(final_metrics.keys()),

    "score":
    list(final_metrics.values())

})


print("\n")
print("FINAL METRICS")

print(
    final_metrics_df.round(4)
)


final_metrics_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "final_metrics.csv"
    ),

    index=False

)


plt.figure(
    figsize=(11, 6)
)


bars = plt.bar(

    final_metrics_df["metric"],

    final_metrics_df["score"]

)


plt.ylim(
    0,
    1.05
)


plt.ylabel(
    "Score"
)


plt.title(
    "Final Fraud Detection Model Performance"
)


plt.xticks(
    rotation=25,
    ha="right"
)


for bar in bars:

    height = bar.get_height()

    plt.text(

        bar.get_x()
        +
        bar.get_width() / 2,

        height + 0.015,

        f"{height:.3f}",

        ha="center"

    )


plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "11_final_metrics.png"
    ),

    dpi=200

)


plt.show()


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n")
print("=" * 90)
print("FEATURE IMPORTANCE")
print("=" * 90)


permutation = permutation_importance(

    best_model,

    X_test,

    y_test,

    scoring="average_precision",

    n_repeats=5,

    random_state=RANDOM_STATE,

    n_jobs=-1

)


feature_importance = pd.DataFrame({

    "feature":

    X_test.columns,

    "importance_mean":

    permutation.importances_mean,

    "importance_std":

    permutation.importances_std

})


feature_importance = (

    feature_importance

    .sort_values(

        "importance_mean",

        ascending=False

    )

)


print(

    feature_importance.round(5)
    .to_string(index=False)

)


feature_importance.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "feature_importance.csv"
    ),

    index=False

)


# ============================================================
# FEATURE IMPORTANCE PLOT
# ============================================================

plt.figure(
    figsize=(9, 7)
)


plt.barh(

    feature_importance["feature"][::-1],

    feature_importance[
        "importance_mean"
    ][::-1]

)


plt.xlabel(
    "Mean Decrease in PR-AUC"
)


plt.ylabel(
    "Feature"
)


plt.title(
    f"Permutation Feature Importance — {best_model_name}"
)


plt.tight_layout()


plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "12_feature_importance.png"
    ),

    dpi=200

)


plt.show()


# ============================================================
# LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

if "Logistic" in best_model_name:

    print("\n")
    print("-" * 90)
    print("LOGISTIC REGRESSION COEFFICIENTS")
    print("-" * 90)


    fitted_preprocessor = (
        best_model
        .named_steps[
            "preprocessing"
        ]
    )


    fitted_classifier = (
        best_model
        .named_steps[
            "classifier"
        ]
    )


    transformed_names = (
        fitted_preprocessor
        .get_feature_names_out()
    )


    coefficients = pd.DataFrame({

        "feature":
        transformed_names,

        "coefficient":
        fitted_classifier.coef_[0]

    })


    coefficients["odds_ratio"] = (

        np.exp(
            coefficients[
                "coefficient"
            ]
        )

    )


    coefficients = (

        coefficients

        .sort_values(
            "coefficient"
        )

    )


    print(

        coefficients
        .round(5)
        .to_string(index=False)

    )


    coefficients.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "logistic_coefficients.csv"
        ),

        index=False

    )


# ============================================================
# RANDOM FOREST INTERNAL FEATURE IMPORTANCE
# ============================================================

if "Random Forest" in best_model_name:

    print("\n")
    print("-" * 90)
    print("RANDOM FOREST INTERNAL FEATURE IMPORTANCE")
    print("-" * 90)


    fitted_preprocessor = (
        best_model
        .named_steps[
            "preprocessing"
        ]
    )


    fitted_classifier = (
        best_model
        .named_steps[
            "classifier"
        ]
    )


    transformed_names = (
        fitted_preprocessor
        .get_feature_names_out()
    )


    rf_importance = pd.DataFrame({

        "feature":
        transformed_names,

        "importance":
        fitted_classifier.feature_importances_

    })


    rf_importance = (

        rf_importance

        .sort_values(
            "importance",
            ascending=False
        )

    )


    print(

        rf_importance
        .head(30)
        .round(5)
        .to_string(index=False)

    )


    rf_importance.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "random_forest_internal_importance.csv"
        ),

        index=False

    )


# ============================================================
# FINAL MODEL SERIALIZATION
# ============================================================

print("\n")
print("=" * 90)
print("MODEL SERIALIZATION")
print("=" * 90)


MODEL_PATH = os.path.join(

    OUTPUT_DIR,

    "final_fraud_classifier.joblib"

)


joblib.dump(

    best_model,

    MODEL_PATH

)


print(
    "Model saved to:"
)

print(
    MODEL_PATH
)


# ============================================================
# SAVE MODEL METADATA
# ============================================================

metadata = {

    "model":
    best_model_name,

    "target":
    TARGET,

    "features":
    FEATURES,

    "test_size":
    TEST_SIZE,

    "random_state":
    RANDOM_STATE,

    "fraud_prevalence":
    float(fraud_rate),

    "decision_threshold":
    float(best_threshold),

    "metrics":
    final_metrics

}


metadata_path = os.path.join(

    OUTPUT_DIR,

    "model_metadata.json"

)


import json


with open(

    metadata_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        metadata,

        file,

        indent=4

    )


print(
    "Metadata saved to:"
)

print(
    metadata_path
)


# ============================================================
# INFERENCE EXAMPLE
# ============================================================

print("\n")
print("=" * 90)
print("INFERENCE EXAMPLE")
print("=" * 90)


# Example new transaction

new_transaction = pd.DataFrame([{

    "amount":
    125.50,

    "transaction_hour":
    23,

    "merchant_category":
    "online",

    "foreign_transaction":
    1,

    "location_mismatch":
    1,

    "device_trust_score":
    35,

    "velocity_last_24h":
    7,

    "cardholder_age":
    42

}])


# ------------------------------------------------------------
# Apply exactly the same feature engineering used during
# training.
# ------------------------------------------------------------

new_transaction["amount_log1p"] = (

    np.log1p(
        new_transaction["amount"]
    )

)


new_transaction["hour_sin"] = (

    np.sin(

        2
        *
        np.pi
        *
        new_transaction[
            "transaction_hour"
        ]
        /
        24

    )

)


new_transaction["hour_cos"] = (

    np.cos(

        2
        *
        np.pi
        *
        new_transaction[
            "transaction_hour"
        ]
        /
        24

    )

)


new_transaction["risk_flags"] = (

    new_transaction[
        "foreign_transaction"
    ]
    +
    new_transaction[
        "location_mismatch"
    ]

)


new_transaction["amount_x_velocity"] = (

    new_transaction[
        "amount_log1p"
    ]
    *
    (
        1
        +
        new_transaction[
            "velocity_last_24h"
        ]
    )

)


# Keep exactly the training columns

new_transaction = (
    new_transaction[
        FEATURES
    ]
)


# ------------------------------------------------------------
# Prediction probability
# ------------------------------------------------------------

fraud_probability = (

    best_model

    .predict_proba(
        new_transaction
    )[:, 1][0]

)


# ------------------------------------------------------------
# Default 0.50 prediction
# ------------------------------------------------------------

default_prediction = int(

    fraud_probability >= 0.50

)


# ------------------------------------------------------------
# Optimized threshold prediction
# ------------------------------------------------------------

optimized_prediction = int(

    fraud_probability
    >=
    best_threshold

)


print(
    f"\nFraud Probability: "
    f"{fraud_probability:.4f}"
)


print(
    f"Default 0.50 Prediction: "
    f"{default_prediction}"
)


print(
    f"Optimized Threshold: "
    f"{best_threshold:.2f}"
)


print(
    f"Optimized Prediction: "
    f"{optimized_prediction}"
)


if optimized_prediction == 1:

    print(
        "\nDECISION: FLAG TRANSACTION FOR FRAUD REVIEW"
    )

else:

    print(
        "\nDECISION: TRANSACTION APPEARS LEGITIMATE"
    )


# ============================================================
# SAVE INFERENCE SCRIPT
# ============================================================

inference_script = f'''

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = r"{MODEL_PATH}"

THRESHOLD = {best_threshold}


model = joblib.load(
    MODEL_PATH
)


transaction = pd.DataFrame([{{

    "amount": 125.50,

    "transaction_hour": 23,

    "merchant_category": "online",

    "foreign_transaction": 1,

    "location_mismatch": 1,

    "device_trust_score": 35,

    "velocity_last_24h": 7,

    "cardholder_age": 42

}}])


# Feature engineering

transaction["amount_log1p"] = (
    np.log1p(
        transaction["amount"]
    )
)


transaction["hour_sin"] = (
    np.sin(
        2
        *
        np.pi
        *
        transaction["transaction_hour"]
        /
        24
    )
)


transaction["hour_cos"] = (
    np.cos(
        2
        *
        np.pi
        *
        transaction["transaction_hour"]
        /
        24
    )
)


transaction["risk_flags"] = (
    transaction["foreign_transaction"]
    +
    transaction["location_mismatch"]
)


transaction["amount_x_velocity"] = (
    transaction["amount_log1p"]
    *
    (
        1
        +
        transaction["velocity_last_24h"]
    )
)


features = {FEATURES!r}


transaction = transaction[features]


probability = (
    model
    .predict_proba(
        transaction
    )[:, 1][0]
)


prediction = int(
    probability >= THRESHOLD
)


print(
    "Fraud probability:",
    round(
        float(probability),
        4
    )
)


print(
    "Prediction:",
    prediction
)


'''


inference_path = os.path.join(

    OUTPUT_DIR,

    "inference_example.py"

)


with open(

    inference_path,

    "w",

    encoding="utf-8"

) as file:

    file.write(
        inference_script
    )


print(
    "\nInference script saved to:"
)

print(
    inference_path
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 90)
print("PIPELINE COMPLETE")
print("=" * 90)


print(
    f"""
Dataset
-------
Rows:                  {len(df):,}
Columns:               {df.shape[1]}
Fraud prevalence:      {fraud_rate:.4%}

Model
-----
Best model:            {best_model_name}

Performance
-----------
Accuracy:              {final_metrics["Accuracy"]:.4f}
Balanced Accuracy:     {final_metrics["Balanced Accuracy"]:.4f}
Precision:             {final_metrics["Precision"]:.4f}
Recall:                {final_metrics["Recall"]:.4f}
F1:                    {final_metrics["F1"]:.4f}
ROC-AUC:               {final_metrics["ROC-AUC"]:.4f}
PR-AUC:                {final_metrics["PR-AUC"]:.4f}

Threshold
---------
Default threshold:     0.50
Optimized F1 threshold: {best_threshold:.2f}

Output directory
----------------
{OUTPUT_DIR}

Model
-----
{MODEL_PATH}
"""
)


print("\nGenerated files:")

for filename in sorted(
    os.listdir(
        OUTPUT_DIR
    )
):

    print(
        "  ",
        filename
    )


print("\n")
print("=" * 90)
print("END")
print("=" * 90)