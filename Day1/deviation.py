import numpy as np
#data
data = [10, 20, 30, 40, 50]

# Sample standard deviation (ddof=1)
# This is the most common choice for real-world datasets
sample_std = np.std(data, ddof=1)

# Population standard deviation (ddof=0)
pop_std = np.std(data, ddof=0)

print(f"Sample Standard Deviation: {sample_std:.2f}")
print(f"Population Standard Deviation: {pop_std:.2f}")
