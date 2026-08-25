import numpy as np
from scipy import stats
import pandas as pd

# Sam's claim: City average = 60s, Sam's sample = 30 coffees with avg = 55s ,
sam_times = np.random.normal(58, 5, 30) # Simulated data for Sam
city_avg = 60
print(f"sam's times: {sam_times}")
print(f"Sam's sample mean: {np.mean(sam_times):.2f}")
print(f"City average: {city_avg}")
#Z-score calculation for Sam's sample mean
z_score = (np.mean(sam_times) - city_avg) / (np.std(sam_times, ddof=1) / np.sqrt(len(sam_times)))
print(f"Z-score: {z_score:.4f}")

#p-value calculation with z_score
p_val_sam = 2 * (1 - stats.norm.cdf(abs(z_score)))

#p_value calculation using t-test
#t_stat, p_val_sam = stats.ttest_1samp(sam_times, city_avg)

print("--- Sam the Barista Hypothesis Test ---")
print(f"P-value: {p_val_sam:.4f}")
if p_val_sam < 0.05:
    print("Result: Reject Null Hypothesis. Sam is statistically significantly faster!")
else:
    print("Result: Fail to reject Null. Sam's speed is likely just random variation.")

