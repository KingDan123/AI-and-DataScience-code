from scipy import stats

data = [1, 2, 2, 3, 3, 3, 4]

# keepdims=True ensures the output maintains the array dimensions

mode_result = stats.mode(data, keepdims=True)

print(f"Mode: {mode_result.mode[0]}") 
# Output: 3
from collections import Counter

 # Bimodal dataset: 2 and 3 both appear twice 
data_bi = [1, 2, 2, 3, 3, 4] 

# Multimodal dataset: 1, 2, and 3 all appear twice 
data_multi = [1, 1, 2, 2, 3, 3, 4] 

def get_all_modes(data):
    counts = Counter(data) 
    max_freq = max(counts.values()) 
    return [val for val, count in counts.items() if count == max_freq] 

print(f"Bimodal modes: {get_all_modes(data_bi)}") # Output: [2, 3] 
print(f"Multimodal modes: {get_all_modes(data_multi)}") # Output: [1, 2, 3]
