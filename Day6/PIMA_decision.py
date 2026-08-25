import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# 1. Load the Pima Indians Diabetes Dataset directly from an online source
url = r"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

#data cleaning: replace zero values in certain columns with NaN and then fill them with the median of the column
columns_with_zero_as_missing = ['glucose', 'bp', 'skin', 'insulin', 'bmi']
for column in columns_with_zero_as_missing:
    df[column] = df[column].replace(0, np.nan)
    median_value = df[column].median()
    df[column] = df[column].fillna(median_value)


# 2. Split features and target
X = df.drop('outcome', axis=1)
y = df['outcome']

# 3. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# 4. Train Decision Tree Classifier (limited depth for readability)
dt_model = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
dt_model.fit(X_train, y_train)

# 5. Plot the Decision Tree
plt.figure(figsize=(14, 8))
plot_tree(dt_model, feature_names=list(X.columns), class_names=['Healthy', 'Diabetic'], filled=True, rounded=True)
plt.title("Decision Tree on Pima Indians Diabetes Dataset")
plt.show()

#predict on new data
new_data = pd.DataFrame({
    'preg': [2],
    'glucose': [142],
    'bp': [88],
    'skin': [20],
    'insulin': [89],
    'bmi': [35.0],
    'pedigree': [0.5],
    'age': [28]
})
new_predictions = dt_model.predict(new_data)
print("Predictions for new data:")
if new_predictions[0] == 1:
    print("The model predicts: Diabetic")
else:
    print("The model predicts: Healthy")




