import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# 1. Load the Pima Indians Diabetes Dataset directly from an online source
url = r"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# 2. Split features and target
X = df.drop('outcome', axis=1)
y = df['outcome']

# 3. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# 4. Train Decision Tree with customized hyperparameters:
# - criterion: can be 'gini' (Gini Impurity) or 'entropy' (Information Gain)
# - max_depth: restricts how deep the tree can grow (prevents overfitting)
# - min_samples_split: minimum number of samples required to split an internal node
dt_model = DecisionTreeClassifier(
    criterion='entropy',         # Using entropy for Information Gain
    max_depth=3,                 # Restricting depth to 3 levels
    min_samples_split=20,        # Requiring at least 20 samples to make a split
    random_state=42
)

dt_model.fit(X_train, y_train)

# 5. Plot the Decision Tree
plt.figure(figsize=(14, 8))
plot_tree(dt_model, feature_names=list(X.columns), class_names=['Healthy', 'Diabetic'], filled=True, rounded=True)
plt.title("Decision Tree (Criterion: Entropy, Max Depth: 3, Min Samples Split: 20)")
plt.show()
