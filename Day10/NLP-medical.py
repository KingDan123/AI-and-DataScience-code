import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Load the real dataset from Hugging Face(30000 clinical notes)
print("Loading dataset from Hugging Face... (This may take a moment)")
#install pip install fsspec huggingface_hub
df = pd.read_json("hf://datasets/AGBonnet/augmented-clinical-notes/augmented_notes_30K.jsonl", lines=True)
# 2. Extract and engineer target variables
# The text column in this dataset is named 'note'
notes = df['note'].astype(str).tolist()

# Create a synthetic target flag based on keyword matching for training
diabetes_keywords = ['diabetes', 'diabetic', 'metformin', 't2dm', 'insulin', 'hyperglycemia']
labels = [
    1 if any(keyword in note.lower() for keyword in diabetes_keywords) else 0 
    for note in notes
]

# Print class distribution to verify balance
print(f"Total notes loaded: {len(notes)}")
print(f"Positive diabetes cases: {sum(labels)}")
print(f"Negative cases: {len(labels) - sum(labels)}")

# 3. Split data into training and testing sets (stratified to ensure balance)
X_train_text, X_test_text, y_train, y_test = train_test_split(
    notes, labels, test_size=0.3, random_state=42, stratify=labels
)

# 4. Convert text to TF-IDF features: TF=number of times a term appears in a document, IDF=log(N/n) where N=total documents, n=documents containing the term
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
X_train = tfidf.fit_transform(X_train_text)
X_test = tfidf.transform(X_test_text)
#TF-IDF statistics
print(f"TF-IDF feature matrix shape: {X_train.shape}")
print(f"TF-IDF vocabulary size: {len(tfidf.vocabulary_)}")

# 5. Train a text classifier
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# 6. Predict and evaluate
y_pred = clf.predict(X_test)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, zero_division=0))

# 7. Plotting the confusion matrix and evaluation metrics
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Print standard validation metrics
mse = ((y_test - y_pred) ** 2).mean()
rmse = mse ** 0.5
accuracy = (y_test == y_pred).mean()
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Accuracy: {accuracy:.4f}")

# Plotting the confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()

# Add tick marks and labels
classes = ['No Diabetes', 'Diabetes']
tick_marks = range(len(classes))
plt.xticks(tick_marks, classes)
plt.yticks(tick_marks, classes)

plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()

# 8. Function to predict diabetes from a new clinical note
def predict_diabetes(clinical_note):
    note_vector = tfidf.transform([clinical_note])
    prediction = clf.predict(note_vector)
    return "Diabetes" if prediction[0] == 1 else "No Diabetes"

# Example usage with custom unseen note
new_note = "Patient presents with high blood sugar levels and a history of diabetes."
result = predict_diabetes(new_note)
print(f"\nPrediction for new clinical note: {result}")
