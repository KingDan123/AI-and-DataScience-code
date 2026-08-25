import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# 1. Create the Simulated Fintech Dataset
# A mix of normal transactions and obvious anomalies (fraud)
data = {
    'Amount': [25.00, 150.00, 3000.00, 15.00, 8500.00, 45.00],
    'Distance_km': [5, 12, 450, 2, 8000, 15],
    'International': [0, 0, 1, 0, 1, 0],
    'Is_Fraud': [0, 0, 1, 0, 1, 0] # 0 = Safe, 1 = Fraud
}

df = pd.DataFrame(data)

# Separate features (X) and the target label (y)
X = df[['Amount', 'Distance_km', 'International']]
y = df['Is_Fraud']

# 2. Scale the Data
# SVM is highly sensitive to the scale of the data. 
# We must shrink large values (like an 8500 amount) so they don't overpower smaller ones (like a 1 for international).
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Train the Support Vector Machine
# We use a linear kernel to draw a straight mathematical line between safe and fraudulent transactions.
model = SVC(kernel='linear', C=1.0)
model.fit(X_scaled, y)

print("✅ Fraud Detection Model Trained Successfully.\n")

# 4. Deploy and Test on a New Transaction
# A user suddenly attempts a 4,200 transfer from 2,500 km away, internationally.
new_transaction = pd.DataFrame({
    'Amount': [450.00],
    'Distance_km': [25],
    'International': [0]
})

# We must scale the new transaction using the EXACT same rules we used for the training data
new_transaction_scaled = scaler.transform(new_transaction)

# Make the prediction
prediction = model.predict(new_transaction_scaled)

print("=== NEW TRANSACTION ALERT ===")
print(f"Amount: {new_transaction['Amount'][0]}")
print(f"Distance: {new_transaction['Distance_km'][0]} km")
print(f"International: {'Yes' if new_transaction['International'][0] == 1 else 'No'}")
print("-----------------------------")
if prediction[0] == 1:
    print("🚨 STATUS: FRAUD DETECTED. Transaction Blocked.")
else:
    print("✅ STATUS: SAFE. Transaction Approved.")
