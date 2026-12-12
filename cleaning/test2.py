"""
Healthcare Data Science & Machine Learning Workflows
Structured under the 6-Step ML Modeling Framework:
1. Problem Definition
2. Data
3. Evaluation
4. Features
5. Modeling
6. Experiments
"""
#import necessary libraries
import pandas as pd
import numpy as np





print("\n\nStep 1: Problem Definition")
#problem definition 
#Goal:model that warns nurses 6 hours before a patient develops sepsis
#metrics:accuracy,precision,recall,f1-score
#plot everything

print("=" * 70)
print("Scenario: Early sepsis warning for TASH ICU patients")
print("=" * 70)


print("\n\nStep 2: Data")
#load data
df=pd.read_csv(r"./data/icu_timeseries.csv")
print("Initial Dataset Sample:")
print(df.head(10))
#data shape
print(f"data shape : {df.shape}")
#data types
print(f"Data Types: \n{df.dtypes}")
#missing data
print(f"missing data: \n {df.isna().sum()}")
#sort data
df["timestamp"] = pd.to_datetime(df["timestamp"])
df=df.sort_values(by=["patient_id", "timestamp"]).reset_index(drop=True)
print("Data sorted by patient_id and timestamp.")
print("Data after sorting:\n", df.head(10))

#drop duplicate
intial_length=len(df)
df=df.drop_duplicates().reset_index(drop=True)
print(f"length without duplicate: {intial_length -len(df)} ")

#sex in lower case
df["sex"]=df["sex"].str.lower()
print("Data after converting sex to lower case:\n", df.head(10))

#fix >42 temperature
df.loc[df["temp"] > 42, "temp"] = (df["temp"] -32)*5/9
print("Data after fixing temperature values > 42:\n", df.head(10))

#clip spO2 to 100,heart_rate to 200,lactate to 0
df["spo2"] = df["spo2"].clip(lower=0,upper=100)
df["heart_rate"] = df["heart_rate"].clip(lower=0,upper=200)
df["lactate"] = df["lactate"].clip(lower=0)
print("Data after clipping spo2, heart_rate, and lactate:\n", df.head(10))

#missing values mitigation
#lactate missing values imputation with indicator
df["lactate_measured"] = df["lactate"].notna().astype(int)

#fill missing values with forward fill 
vital_cols = ["heart_rate", "resp_rate", "temp", "spo2", "sbp", "lactate"]
df[vital_cols] = df.groupby("patient_id")[vital_cols].transform(lambda group: group.ffill())

#fill missing values with median for remaining missing values
for col in vital_cols:
    median_value = df[col].median()
    df[col] = df[col].fillna(median_value)
    print(f"Missing values in {col} filled with median: {median_value}")

#final check for missing values
print("Final check for missing values:\n", df.isna().sum())


#plot distributions of vital signs
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 8))
for i, col in enumerate(vital_cols):
    plt.subplot(2, 3, i + 1)
    df[col].hist(bins=30)
    plt.title(col)

plt.tight_layout()
plt.show()

print("\n\nStep 3: Evaluation")




#step 4: Features

df=df.sort_values(by=["patient_id", "timestamp"]).reset_index(drop=True)

#feature engineering: rolling mean and std for vital signs
window_size = 6  # 6-hour rolling window
patient_groups = df.groupby("patient_id")
#rolling features
for col in vital_cols:
    df[f"{col}_rolling_mean"] = patient_groups[col].transform(lambda x: x.rolling(window=window_size, min_periods=1).mean())
    df[f"{col}_rolling_max"] = patient_groups[col].transform(lambda x: x.rolling(window=window_size, min_periods=1).max())
    df[f"{col}_rolling_min"] = patient_groups[col].transform(lambda x: x.rolling(window=window_size, min_periods=1).min())
    
    
#Rate of change features
for col in vital_cols:
    df[f"{col}_roc"] = patient_groups[col].transform(lambda x: x.diff().fillna(0))
#cumcount of hours since admission for each patient
df["hours_since_admission"] = patient_groups.cumcount()
#encode sex and ward as categorical variables
df=pd.get_dummies(df, columns=["sex", "ward"], drop_first=True)

print("Engineered feature columns sample:")
print(
    df[
        [
            "patient_id",
            "heart_rate",
            "heart_rate_rolling_mean",
            "heart_rate_rolling_max",
            "heart_rate_rolling_min",
            "heart_rate_roc",
            "hours_since_admission",
        ]
    ].head()
)


#step 5: Modeling
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler

#train-test split with stratification and group awareness
from sklearn.model_selection import train_test_split

#cv results
cv_results = []

from sklearn.model_selection import StratifiedGroupKFold
sfgk=StratifiedGroupKFold(n_splits=5)
#split data in to training with group stratification
X=df.drop(columns=["sepsis_next_6h","timestamp","patient_id"])
y=df["sepsis_next_6h"]
groups=df["patient_id"]
for fold, (train_idx, val_idx) in enumerate(sfgk.split(X, y,groups)):
    print(f"Fold {fold}:")
    print(f"  Train Indices: {train_idx}")
    print(f"  Validation Indices: {val_idx}")
    
    # Slice the data
    train_data = df.iloc[train_idx]
    val_data = df.iloc[val_idx]
    
    # Inspecting how the groups and labels were split
    train_groups = train_data["patient_id"].unique()
    val_groups = val_data["patient_id"].unique()
    
    print(f"  Train Patients: {train_groups} | Train Class Distribution: {np.bincount(train_data['sepsis_next_6h'])}")
    print(f"  Val Patients  : {val_groups}   | Val Class Distribution:   {np.bincount(val_data['sepsis_next_6h'])}")
    print("-" * 65)
    
    x_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    x_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")),
    ])
    
    pipeline.fit(x_train, y_train)
    y_val_pred = pipeline.predict(x_val)
    pr_auc = average_precision_score(y_val, y_val_pred)
    roc_auc = roc_auc_score(y_val, y_val_pred)
    cv_results.append({
        "fold": fold,
        "y_val": y_val,
        "y_val_pred": y_val_pred,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc
    })
    print(f"Fold {fold} PR-AUC: {pr_auc:.4f}")
    print(f"Fold {fold} ROC-AUC: {roc_auc:.4f}")

#compare average metrics across folds
avg_pr_auc = np.mean([result["pr_auc"] for result in cv_results])
avg_roc_auc = np.mean([result["roc_auc"] for result in cv_results])
print(f"\nAverage PR-AUC across folds: {avg_pr_auc:.4f}")
print(f"Average ROC-AUC across folds: {avg_roc_auc:.4f}")
    

