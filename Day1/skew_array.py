import numpy as np
from scipy.stats import skew

# 1. Symmetrical Distribution (Normal-like)
# Data is balanced on both sides of the center
data_sym = np.array([1, 2, 3, 4, 5, 6, 7]) 
#histogram for symmetrical distribution
import matplotlib.pyplot as plt
plt.hist(data_sym, bins=10)
plt.title("Symmetrical Distribution")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()

print(f"Symmetrical Skew: {skew(data_sym):.2f}") 

# 2. Positive Skew (Right-skewed)
# A few very high values pull the mean to the right of the median
data_pos = np.array([1, 2, 2, 3, 3, 3, 10]) 
#display matplot skew
import matplotlib.pyplot as plt
plt.hist(data_pos, bins=10)
plt.title("Positive Skew")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()

print(f"Positive Skew: {skew(data_pos):.2f}")

# 3. Negative Skew (Left-skewed)
# A few very low values pull the mean to the left of the median
data_neg = np.array([1, 8, 8, 9, 9, 9, 10]) 
plt.hist(data_neg, bins=10)
plt.title("Negative Skew")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()
print(f"Negative Skew: {skew(data_neg):.2f}")