import numpy as np
from scipy.spatial import distance

# Define two hypothetical customer profiles: [Annual Income, Spending Score]
customer_A = np.array([30, 80])
customer_B = np.array([90, 20])

# 1. Calculate Euclidean Distance
euclidean_dist = distance.euclidean(customer_A, customer_B)
print(f"Euclidean Distance: {euclidean_dist:.2f}")

# 2. Calculate Manhattan Distance
manhattan_dist = distance.cityblock(customer_A, customer_B)
print(f"Manhattan Distance: {manhattan_dist:.2f}")

#Plotting the two customer points for visualization
import matplotlib.pyplot as plt

plt.scatter(customer_A[0], customer_A[1], color='blue', label='Customer A')
plt.scatter(customer_B[0], customer_B[1], color='red', label='Customer B')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Profiles')
plt.legend()
plt.show()

#plot distance lines both ways
plt.plot([customer_A[0], customer_B[0]], [customer_A[1], customer_B[1]], 'k--', label='Euclidean Distance')
plt.plot([customer_A[0], customer_A[0]], [customer_A[1], customer_B[1]], 'g--', label='Manhattan Distance (vertical)')
plt.plot([customer_A[0], customer_B[0]], [customer_B[1], customer_B[1]], 'g--', label='Manhattan Distance (horizontal)')
plt.scatter(customer_A[0], customer_A[1], color='blue', label='Customer A')
plt.scatter(customer_B[0], customer_B[1], color='red', label='Customer B')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Distance Metrics Visualization')
plt.legend()
plt.show()