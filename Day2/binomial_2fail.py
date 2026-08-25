import scipy.stats as stats

# Define parameters for the medical device test
n_trials = 2              # We are running 2 tests
success_rate = 0.99       # 99% success rate
failure_rate = 1 - success_rate # 1% failure rate

# We want to find the probability of EXACTLY 2 failures (k=2)
# The binom.pmf function calculates the Probability Mass Function
# formula: binom.pmf(k, n, p) where p is the probability of the event we are counting
prob_two_failures = stats.binom.pmf(k=2, n=n_trials, p=failure_rate)

print(f"--- Reliability Analysis ---")
print(f"Number of tests: {n_trials}")
print(f"Failure rate per test: {failure_rate:.2%}")
print(f"Probability of failing twice in a row: {prob_two_failures:.6f}")

# Explanation of the result:
# 0.01 * 0.01 = 0.0001
#plotting the probability mass function for 0, 1, and 2 failures
import matplotlib.pyplot as plt
plt.bar([0, 1, 2], [stats.binom.pmf(k=0, n=n_trials, p=failure_rate),
                    stats.binom.pmf(k=1, n=n_trials, p=failure_rate),
                    stats.binom.pmf(k=2, n=n_trials, p=failure_rate)])
plt.title("Probability of Failures in 2 Tests")
plt.xlabel("Number of Failures")
plt.ylabel("Probability")
plt.show()