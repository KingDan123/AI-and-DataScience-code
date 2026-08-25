import numpy as np
from scipy import stats

# Simple array
data = np.array([10, 12, 12, 13, 12, 11, 100]) # 100 is clearly an outlier
#mean
print(f"Mean: {np.mean(data)}")
#standard deviation
print(f"Standard Deviation: {np.std(data)}")

# Calculate Z-scores for every point
z_scores = stats.zscore(data)
#calculate IQR
Q1 = np.percentile(data, 25)
print(f"Q1: {Q1}")
Q3 = np.percentile(data, 75)
print(f"Q3: {Q3}")
IQR = Q3 - Q1
print(f"IQR: {IQR}")
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
print(f"Lower Bound: {lower_bound}")
print(f"Upper Bound: {upper_bound}")


# Flag indices where absolute Z-score is greater than 2 (using 2 for this small sample)
outliers = np.where(np.abs(z_scores) > 2)

print(f"Outlier values: {data[outliers]}") 
# Output: [100]
#plotting the data with outliers
import matplotlib.pyplot as plt
plt.boxplot(data, vert=False)
plt.title("Boxplot of Data with Outliers")
plt.xlabel("Value")
plt.show()