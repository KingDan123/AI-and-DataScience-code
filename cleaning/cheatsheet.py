"""
ML EXAM SNIPPETS -- copy a block, change the column names, done.
Every block below was run and tested. Search for the "# ====" headers.
"""

# ==== 0. IMPORTS (paste all) ====================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, cross_validate, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score)

# ---- demo data (DELETE on exam day, use the real df) ----------
rng = np.random.default_rng(42)
n = 400
df = pd.DataFrame({
    "age": rng.integers(1, 80, n).astype(float),
    "temp": rng.normal(37.5, 1.2, n),
    "sex": rng.choice(["M", "F"], n),
    "facility": rng.choice(["tash", "zewditu", "other"], n),
})
df.loc[rng.choice(n, 20, replace=False), "age"] = np.nan          # missing values
df["target"] = ((df["temp"] > 38) & (rng.random(n) > 0.3)).astype(int)

TARGET = "target"
X = df.drop(columns=TARGET)
y = df[TARGET]


# ==== 1. QUICK EDA (always do first, say what you see) ===========
def eda(df, target):
    print(df.shape)
    print(df.dtypes)
    print(df.isna().sum())
    print(df.duplicated().sum(), "duplicate rows")
    print(df[target].value_counts(normalize=True))   # CLASS BALANCE


# ==== 2. SPLIT (stratify keeps class ratio) ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ==== 3. PIPELINE (preprocess + model in ONE object) =============
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

preprocess = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

pipe = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))
# WHY a pipeline: imputer/scaler are fit on TRAIN only -> no data leakage.


# ==== 4. CROSS-VALIDATION ========================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 4a. one metric
scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
print(f"F1: {scores.mean():.3f} +/- {scores.std():.3f}")

# 4b. several metrics
res = cross_validate(pipe, X, y, cv=cv,
                     scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
print(pd.DataFrame(res).mean())

# 4c. manual loop (when asked "write the CV loop yourself")
fold_scores = []
for tr_idx, va_idx in cv.split(X, y):
    pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    pred = pipe.predict(X.iloc[va_idx])
    fold_scores.append((pred == y.iloc[va_idx]).mean())
print("manual CV accuracy:", np.mean(fold_scores))

# 4d. hyperparameter search (param names = stepname__param)
grid = GridSearchCV(
    Pipeline([("prep", preprocess),
              ("model", RandomForestClassifier(random_state=42))]),
    param_grid={"model__n_estimators": [100, 200], "model__max_depth": [3, 5, None]},
    cv=cv, scoring="f1", n_jobs=-1,
)
grid.fit(X_train, y_train)
print(grid.best_params_, grid.best_score_)


# ==== 5. CONFUSION MATRIX ========================================
cm = confusion_matrix(y_test, y_pred)
print(cm)                       # [[TN FP],[FN TP]]

# 5a. matplotlib
fig, ax = plt.subplots(figsize=(4, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Negative", "Positive"], cmap="Blues", ax=ax
)
ax.set_title("Confusion matrix")
plt.tight_layout()
plt.savefig("cm.png", dpi=120)
plt.close()

# 5b. plotly (interactive)
fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                x=["Pred Neg", "Pred Pos"], y=["True Neg", "True Pos"],
                title="Confusion matrix")
# fig.show()

# Reading it (SAY THIS): FN = missed sick patients (worst in health);
# FP = false alarms. Pick recall vs precision based on that cost.


# ==== 6. PLOTLY EXPRESS CHEAT LIST ===============================
# Every call returns a fig. Use fig.show() or fig.write_html("f.html").
fig = px.histogram(df, x="age", color=TARGET, nbins=20, barmode="overlay")
fig = px.box(df, x="facility", y="temp", color=TARGET)
fig = px.scatter(df, x="age", y="temp", color=TARGET, hover_data=["sex"])
fig = px.bar(df.groupby("facility")[TARGET].mean().reset_index(),
             x="facility", y=TARGET, title="Positive rate by facility")
fig = px.line(                                            # time series
    pd.DataFrame({"week": pd.date_range("2026-01-04", periods=10, freq="W"),
                  "rate": rng.random(10)}),
    x="week", y="rate", markers=True)
fig = px.pie(df, names="facility")
fig = px.imshow(df[num_cols + [TARGET]].corr(), text_auto=".2f",
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1)  # correlation
fig.update_layout(title="Title", xaxis_title="X", yaxis_title="Y")
# fig.write_html("plot.html")     # works even without a notebook


# ==== 7. FEATURE IMPORTANCE / COEFFICIENTS =======================
names = pipe.named_steps["prep"].get_feature_names_out()
coefs = pipe.named_steps["model"].coef_[0]
imp = pd.Series(coefs, index=names).sort_values(key=abs, ascending=False)
print(imp.head(10))


# ==== 8. SAVE / LOAD MODEL =======================================
import joblib
joblib.dump(pipe, "model.joblib")
loaded = joblib.load("model.joblib")