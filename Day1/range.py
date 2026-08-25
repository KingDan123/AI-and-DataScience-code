import numpy as np

# Example dataset (Systolic Blood Pressure records)
sbp_records = [110, 120, 130, 140, 150]

# 1. Using NumPy's ptp() function 
# 'ptp' stands for "peak to peak"
range_ptp = np.ptp(sbp_records)

# 2. Manual calculation using max() and min()
range_manual = max(sbp_records) - min(sbp_records)

print(f"Range (NumPy ptp): {range_ptp}")
print(f"Range (Manual): {range_manual}")
# Both will output: 40
