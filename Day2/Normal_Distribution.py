import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

mean, std_dev = 0, 1
#np.linspace creates an array of 100 evenly spaced values from -4 to 4
x = np.linspace(-4, 4, 100)
#norm.pdf(x, mean, std_dev) computes the probability density function for a normal distribution with mean mean and standard deviation std_dev at each point in x
pdf = norm.pdf(x, mean, std_dev)
#pdf calculation oldschool: pdf = (1/(std_dev * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std_dev) ** 2)
#printing the mean, standard deviation, and the first 5 values of the pdf for verification
print(f"--- Normal Distribution Analysis ---")
print(f"Mean: {mean}, Standard Deviation: {std_dev}")
print(f"First 5 x values: {x[:5]}")
print(f"First 5 PDF values: {pdf[:5]}")
plt.plot(x, pdf)
plt.title("Normal Distribution (mean=0, std_dev=1)")
plt.show()