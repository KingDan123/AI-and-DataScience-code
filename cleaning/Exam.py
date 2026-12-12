import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

#problem definition
print("\n\nStep 1: Problem Definition")
print("Goal: Model that classify heart disease based on patient data")
print("Target Variable: 'target' (1 = presence of heart disease, 0 = absence of heart disease)")
print("Features: age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal")

df=pd.read_csv(r"./data/UCI Heart Disease Dataset.csv")
print("Initial Dataset Sample:")
print(df.head(10))

#data shape
print(f"data shape : {df.shape}")
#data types
print(f"Data Types: \n{df.dtypes}")

#summary statistics
print(f"Summary Statistics: \n{df.describe()}")

#missing data
print(f"missing data: \n {df.isna().sum()}")

#handle missing and duplicated data
df=df.drop_duplicates()
df=df.dropna()
print(f"Data shape after cleaning: {df.shape}")

#step 2 Evaluation criteria
print("\n\nStep 2: Evaluation Criteria")
print("Accuracy: Proportion of correctly classified instances")
print("Precision: Proportion of true positive instances among predicted positive instances")
print("Recall: Proportion of true positive instances among actual positive instances")
print("F1 Score: Harmonic mean of precision and recall")

#step 3: Data Preprocessing
print("\n\nStep 3: Data Preprocessing")
x=df.drop('target', axis=1)
y=df['target']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#scale the features training and testing data
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#step 4: Model Selection
print("\n\nStep 4: Model Selection")

pipelines = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier()
    
}

#train and evaluate each model
for name, pipeline in pipelines.items():
    pipeline.fit(x_train_scaled, y_train)
    y_pred = pipeline.predict(x_test_scaled)
    #evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\n{name} Model Evaluation:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
        
