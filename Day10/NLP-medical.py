import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Dummy DataFrame setup (replace this with your actual df)
data = {
    'clinical_note': [
        "Patient diagnosed with type 2 diabetes mellitus, prescribed metformin.",
        "Routine checkup, blood pressure normal, no chronic conditions.",
        "History of diabetes, presenting with elevated blood glucose levels.",
        "Limb injury from a fall, no history of diabetes or metabolic disorders."
    ],
    'diabetes_flag': [1, 0, 1, 0]
}
df = pd.DataFrame(data)

# 2. Extract notes and labels
notes = df['clinical_note'].tolist()
labels = df['diabetes_flag'].tolist()

# 3. Split data into training and testing sets (FIXED: Added stratify=labels)
X_train_text, X_test_text, y_train, y_test = train_test_split(
    notes, labels, test_size=0.5, random_state=42, stratify=labels
)

# 4. Convert text to TF-IDF features
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
X_train = tfidf.fit_transform(X_train_text)
X_test = tfidf.transform(X_test_text)

# 5. Train a text classifier
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# 6. Predict and evaluate
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, zero_division=0))
