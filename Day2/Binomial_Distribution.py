import numpy as np
from scipy.stats import binom
import matplotlib.pyplot as plt

#n,p are the parameters for the binomial distribution
n, p = 10, 0.5
#np.arange creates an array of values from 0 to n (inclusive)
k = np.arange(0, n + 1)
# Formula: binom.pmf(k, n, p) where p is the probability of the event we are counting
pmf = binom.pmf(k, n, p)
print(f"--- Binomial Distribution Analysis ---")
print(f"Parameters: n={n}, p={p}")
print(f"Number of successes (k): {k}")
print(f"PMF values: {pmf}")

plt.bar(k, pmf)
plt.title("Binomial Distribution (n=10, p=0.5)")
plt.xlabel("Number of Successes")
plt.ylabel("Probability")
plt.show()