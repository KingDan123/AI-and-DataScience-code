import math
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# 1. Recreate the Dataset from the Image
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rainy', 'Rainy', 'Overcast'],
    'Temperature': ['Hot', 'Mild', 'Hot', 'Mild', 'Cool', 'Cool'],
    'Play Tennis?': ['No', 'No', 'Yes', 'Yes', 'Yes', 'Yes']#why-? on play tennis? column, because it is the target variable we want to predict based on the features 'Outlook' and 'Temperature'.
}

df = pd.DataFrame(data)

# 2. Manual Calculations for Entropy & Information Gain
def calculate_entropy(y):
    counts = y.value_counts()
    entropy = 0
    for count in counts:
        p = count / len(y)
        entropy -= p * math.log2(p)
    return entropy

def calculate_information_gain(df, feature, target):
    base_entropy = calculate_entropy(df[target])
    weighted_entropy = 0
    
    for val, group in df.groupby(feature):
        prob = len(group) / len(df)
        weighted_entropy += prob * calculate_entropy(group[target])
        
    return base_entropy - weighted_entropy

# 3. Print Manual Metrics
base_entropy = calculate_entropy(df['Play Tennis?'])
ig_outlook = calculate_information_gain(df, 'Outlook', 'Play Tennis?')
ig_temp = calculate_information_gain(df, 'Temperature', 'Play Tennis?')

print("==================================================")
print("            DECISION TREE METRICS REPORT          ")
print("==================================================")
print(f"Base Dataset Entropy        : {base_entropy:.3f}")
print(f"Information Gain (Outlook)    : {ig_outlook:.3f}  <-- Winner")
print(f"Information Gain (Temperature): {ig_temp:.3f}")
print("==================================================\n")

# 4. Train a DecisionTreeClassifier with Scikit-Learn
# Convert categorical strings to numeric codes for scikit-learn
df_encoded = pd.get_dummies(df[['Outlook', 'Temperature']], drop_first=False)
y_encoded = df['Play Tennis?'].apply(lambda x: 1 if x == 'Yes' else 0)

# Train Tree using Entropy criterion
tree_clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
tree_clf.fit(df_encoded, y_encoded)

# Print Text Representation of the Learned Tree
print("=== SCIKIT-LEARN DECISION TREE STRUCTURE ===")
tree_rules = export_text(tree_clf, feature_names=list(df_encoded.columns))
print(tree_rules)

#plotting the decision tree
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 8))
plot_tree(tree_clf, feature_names=list(df_encoded.columns), class_names=['No', 'Yes'], filled=True)
plt.title("Decision Tree: Tennis Example")
plt.show()

# Encode the new sample
new_data = pd.DataFrame({
    'Outlook': ['rainy'],
    'Temperature': ['hot']
})
new_data_encoded = pd.get_dummies(new_data, drop_first=False)

# Align columns with training data
new_data_aligned = new_data_encoded.reindex(columns=df_encoded.columns, fill_value=0)
#print gini and entropy of the new data
# Calculate Gini Impurity for the new data
def calculate_gini(y):
    counts = y.value_counts()
    gini = 1 - sum((count / len(y)) ** 2 for count in counts)
    return gini

# Calculate Entropy for the new data
def calculate_entropy(y):
    counts = y.value_counts()
    entropy = 0
    for count in counts:
        p = count / len(y)
        entropy -= p * math.log2(p)
    return entropy

# Calculate Gini Impurity and Entropy for the new data
new_gini = calculate_gini(new_data_aligned.iloc[0])
new_entropy = calculate_entropy(new_data_aligned.iloc[0])

print(f"Gini Impurity for new data: {new_gini:.3f}")
print(f"Entropy for new data: {new_entropy:.3f}")

# Predict on the aligned DataFrame
prediction = tree_clf.predict(new_data_aligned)
print(f"Prediction for new data: {'Yes' if prediction[0] == 1 else 'No'}")