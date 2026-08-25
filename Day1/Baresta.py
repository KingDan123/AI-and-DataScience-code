import numpy as np

barista_a = np.array([3, 4, 3, 4, 3, 5])
barista_b = np.array([1, 7, 2, 8, 3, 9])

def analyze_performance(data, name):
    print(f"--- {name} ---")
    print(f"Mean: {np.mean(data):.2f}")
    print(f"Variance: {np.var(data, ddof=1):.2f}")
    print(f"Std Deviation: {np.std(data, ddof=1):.2f}")

analyze_performance(barista_a, "Barista A")
analyze_performance(barista_b, "Barista B")