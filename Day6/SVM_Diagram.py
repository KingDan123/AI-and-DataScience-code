import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# 1. Load data and select 2 features for 2D visualization
url = r"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'outcome']
df = pd.read_csv(url, names=names)

# Pick two features for clear 2D plotting
X = df[['glucose', 'bmi']].values
y = df['outcome'].values

# 2. Scale features (essential for SVM)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Train SVM Model with linear kernel to clearly visualize the hyperplane
clf = SVC(kernel='linear', C=1.0)
clf.fit(X_scaled, y)

# 4. Plotting the Decision Boundary, Margins, and Support Vectors
plt.figure(figsize=(10, 6))

# Create a mesh grid to plot the decision region background
x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Contour fill for classes
plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.3)

# Scatter plot of the data points
plt.scatter(X_scaled[y == 0, 0], X_scaled[y == 0, 1], c='blue', label='Healthy (0)', edgecolors='k', marker='o')
plt.scatter(X_scaled[y == 1, 0], X_scaled[y == 1, 1], c='red', label='Diabetic (1)', edgecolors='k', marker='^')

# Plot the Hyperplane and Margins using SVC's built-in decision_function
ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()

xx_line = np.linspace(xlim[0], xlim[1], 30)
yy_line = np.linspace(ylim[0], ylim[1], 30)
YY, XX = np.meshgrid(yy_line, xx_line)
xy = np.vstack([XX.ravel(), YY.ravel()]).T
Z_decision = clf.decision_function(xy).reshape(XX.shape)

# Draw decision boundary (hyperplane) and margins (+1 and -1)
ax.contour(XX, YY, Z_decision, colors='k', levels=[-1, 0, 1], alpha=0.8, linestyles=['--', '-', '--'])

# Highlight the Support Vectors
ax.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1], s=150,
           facecolors='none', edgecolors='black', linewidth=1.5, label='Support Vectors')

plt.xlabel('Glucose (Scaled)')
plt.ylabel('BMI (Scaled)')
plt.title('SVM Decision Boundary, Margins, and Support Vectors')
plt.legend()
plt.show()

#predict new person
new_person = np.array([[120, 30]])  # Example: glucose=120, bmi=30
new_person_scaled = scaler.transform(new_person)
prediction = clf.predict(new_person_scaled)

print(f"Prediction for new person: {prediction[0]}")
probability = clf.decision_function(new_person_scaled)
print(f"Decision function value for new person: {probability[0]}")
print(f"Predicted class for new person: {'Diabetic' if prediction[0] == 1 else 'Healthy'}")
