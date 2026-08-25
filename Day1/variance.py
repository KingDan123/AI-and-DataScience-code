import numpy as np

#data
data = [10, 20, 30, 40, 50]

# Sample variance (requires ddof=1)
sample_var = np.var(data, ddof=1)

# Population variance (default or ddof=0)
pop_var = np.var(data, ddof=0)

print(f"Sample Variance: {sample_var}")
print(f"Population Variance: {pop_var}")
