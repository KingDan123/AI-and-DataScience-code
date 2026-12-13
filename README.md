# AI and Data Science Projects

A collection of Python exercises and applied prototypes covering data analysis, classical machine learning, NLP, and interactive demos. This repository is a learning portfolio; each project should be evaluated on its own data and instructions.

## Selected projects

- **AgriYield** (`AgriYield/`): time-aware crop-yield regression workflow and Streamlit prediction/clustering apps. Requires the separately sourced dataset and local model training; see its README for provenance checks and reproducible setup.
- **Movie recommender** (`Movie_Recomendation/`): exploratory movie analysis and a content/cluster-based recommendation demo using genre features, `StandardScaler`, and K-Means. The app loads saved artifacts from `models/`.
- **Fraud classification** (`fraud_ml_outputs/`): model artifacts, plots, and `model_metadata.json`. The metadata records a tuned Random Forest with accuracy 0.997, balanced accuracy 0.900, precision 1.000, recall 0.800, F1 0.889, ROC-AUC 0.9999, and PR-AUC 0.9939. These are repository-reported results, not an independent reproduction; check the data split, class balance, leakage risk, and threshold before citing them as validated performance.
- **Climate-health alert exploration** (`ClimateHealth_Alert_ML_Pipeline.ipynb`): notebook outlining a forecasting/classification workflow, candidate data sources, validation design, and a synthetic-data mode. Treat it as exploratory until evaluated on appropriate real-world data.
- **Learning exercises** (`Day1/`–`Day10/`, `SQL_pra/`, `data_handling/`): statistics, probability, regression, classification, clustering, dimensionality reduction, data cleaning, SQL, and NLP exercises.

## Technologies

Python, pandas, NumPy, scikit-learn, Jupyter, Streamlit, Plotly, joblib, and SQL. Individual projects may use different dependencies.

## Running interactive demos

Run commands from the repository root after installing the dependencies required by the selected project:

```bash
streamlit run AgriYield/app.py
streamlit run AgriYield/clustering_app.py
streamlit run Movie_Recomendation/app.py
```

Some notebooks and scripts expect local datasets or previously generated artifacts. Review each project's data-loading code before running it. Do not commit credentials, private data, or large generated model files; use `.env.example` for documented configuration names and keep actual `.env` files local.

## Portfolio and reproducibility notes

For each project, document the dataset and source, target definition, preprocessing, train/validation/test strategy, baseline, selected model, metrics appropriate to the task, and known limitations. For imbalanced classification, include confusion matrix, precision, recall, F1, PR-AUC, and the decision threshold. Record library versions and random seeds so results can be reproduced.
