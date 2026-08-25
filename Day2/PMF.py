import numpy as np
import matplotlib.pyplot as plt

# Possible outcomes of a die roll
outcomes = np.arange(1, 7)
# Probability of each outcome is 1/6
pmf_values = np.full(6, 1/6)

plt.stem(outcomes, pmf_values, basefmt=" ")
plt.title("PMF of a Fair 6-Sided Die")
plt.xlabel("Outcome")
plt.ylabel("Probability")
plt.xticks(outcomes)
plt.show()