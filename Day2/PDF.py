import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Generate x-axis data
x = np.linspace(-4, 4, 1000)
# Calculate PDF values
pdf_values = norm.pdf(x, 0, 1)

plt.plot(x, pdf_values, label="Normal PDF")
# Highlight an area under the curve
x_fill = np.linspace(-1, 1, 100)
plt.fill_between(x_fill, norm.pdf(x_fill), color='red', alpha=0.3, label="Probability in range [-1, 1]")
plt.title("PDF of Normal Distribution")
plt.legend()
plt.show()