import pandas as pd

# 1. Input Raw Audit Counts
TN = 99700
FP = 200
FN = 10
TP = 90
total_bags = TN + FP + FN + TP

# 2. Calculate Evaluation Metrics
accuracy = (TP + TN) / total_bags#99790/100000
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

# 3. Print Performance Report
print("==============================================")
print("        AIRPORT SCANNER AUDIT REPORT          ")
print("==============================================")
print(f"Total Bags Screened : {total_bags:,}")
print(f"True Negatives (TN) : {TN:,}  | False Positives (FP): {FP:,}")
print(f"False Negatives (FN): {FN:,}   | True Positives (TP) : {TP:,}")
print("----------------------------------------------")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%  (Alarm Reliability)")
print(f"Recall    : {recall * 100:.2f}%  (Threat Detection Rate)")
print(f"F1-Score  : {f1_score * 100:.2f}%")
print("==============================================")

# 4. Automated Deployment Logic
print("\nDEPLOYMENT DECISION:")
if recall < 0.99:
    print("❌ STATUS: REJECTED")
    print(f"Reason: Recall is too low ({recall*100:.1f}%). The scanner allowed {FN} dangerous items to pass undetected.")
elif precision < 0.15:
    print("⚠️ STATUS: HOLD")
    print("Reason: High detection rate, but precision is too low. Severe operational risk from alarm fatigue.")
else:
    print("✅ STATUS: APPROVED FOR DEPLOYMENT")