import numpy as np

# Sample space: Rolling two dice (sum of outcomes)
#sample_space = [i + j for i in range(1, 7) for j in range(1, 7)]
# Initialize an empty list
sample_space = []

# Nested loops to simulate two dice
for i in range(1, 7):
    for j in range(1, 7):
        dice_sum = i + j
        sample_space.append(dice_sum)

# Output the result
print(f"Sample Space: {sample_space}")

# Event: Getting a sum of 7
event_sum_7 = [outcome for outcome in sample_space if outcome == 7]
#event_sum_7 array
print(f"Event (Sum of 7): {event_sum_7}")

# Calculate probability of getting a sum of 7
probability = len(event_sum_7) / len(sample_space)
print(f"Probability of sum 7: {probability:.4f}")