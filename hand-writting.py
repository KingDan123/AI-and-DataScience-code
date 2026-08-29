import math
import time 
import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

start = time.time() 

# 1. Load and prepare Training Data
MNIST_train_small_df = pd.read_csv('./data/mnist_train_small.csv', sep=',', index_col=0)
print(f"Train Shape: {MNIST_train_small_df.shape}")

# Visualize target balance
sns.countplot(x=MNIST_train_small_df['label'])
plt.show()

print(MNIST_train_small_df['label'].value_counts())

# Split features and labels
X_tr = MNIST_train_small_df.iloc[:, 1:] 
y_tr = MNIST_train_small_df.iloc[:, 0]

X_train, X_test, y_train, y_test = train_test_split(
    X_tr, y_tr, test_size=0.2, random_state=30, stratify=y_tr
)

# 2. Setup Pipeline and Grid Search
steps = [('scaler', StandardScaler()), ('SVM', SVC(kernel='poly'))]
pipeline = Pipeline(steps)

parameters = {'SVM__C': [0.001, 0.1, 100, 10e5], 'SVM__gamma': [10, 1, 0.1, 0.01]}
grid = GridSearchCV(pipeline, param_grid=parameters, cv=5)
grid.fit(X_train, y_train)

print(f"Validation Score = {grid.score(X_test, y_test):3.2f}")
print("Best parameters = ", grid.best_params_)

# Evaluate Train Split Predictions
y_pred = grid.predict(X_test)
print("Sample predictions: ", y_pred[100:105])
print("Sample actuals: ", y_test.iloc[100:105].values)

# Plot sample predictions (Removed the *255 multiplier assuming standard 0-255 raw pixels)
for i in np.random.randint(0, len(X_test), 6):
    two_d = np.reshape(X_test.values[i], (28, 28)).astype(np.uint8)
    plt.title(f'Predicted label: {y_pred[i]}')
    plt.imshow(two_d, interpolation='nearest', cmap='gray')
    plt.show()

print(f"Confusion matrix:\n{confusion_matrix(y_test, y_pred)}")

# 3. Evaluate on an External Test Dataset
MNIST_df = pd.read_csv('./data/mnist_test.csv')
MNIST_test_small_df = MNIST_df.iloc[0:5000].copy()

X_small_test = MNIST_test_small_df.iloc[:, 1:]
Y_small_test = MNIST_test_small_df.iloc[:, 0]

# Rule: Use your already trained grid model directly to score unseen test data
test_score = grid.score(X_small_test, Y_small_test)
y_test_pred = grid.predict(X_small_test)

print(f"Score on the holdout test data set = {test_score:3.2f}")
print(f"Holdout Confusion matrix:\n{confusion_matrix(Y_small_test, y_test_pred)}")

# 4. Optional Custom Handwritten Data Block (Fixed variables placeholder)
# Make sure to define 'new_file_df_hand' properly by importing your custom dataset first!
try:
    X_hand_train = new_file_df_hand.iloc[0:3500, 1:]
    X_hand_test  = new_file_df_hand.iloc[3500:5011, 1:]
    y_hand_train = new_file_df_hand.iloc[0:3500, 0]
    y_hand_test  = new_file_df_hand.iloc[3500:5011, 0]

    # Predict using the trained grid model
    y_hand_pred = grid.predict(X_hand_test)

    for ik in range(0, min(15, len(X_hand_test))):
        three_d = np.reshape(X_hand_test.values[ik], (28, 28)).astype(np.uint8)
        plt.title(f'Handwritten predicted label: {y_hand_pred[ik]}')
        plt.imshow(three_d, interpolation='nearest', cmap='gray')
        plt.show()
except NameError:
    print("\n[Notice] 'new_file_df_hand' dataset not loaded. Skipping custom handwritten evaluation block.")

print(f"Total Execution Time: {time.time() - start:.2f} seconds")
