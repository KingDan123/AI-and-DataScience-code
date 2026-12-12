import array
# Create array
arr = array.array('i', [5, 6, 7, 2, 3, 9])
#  Index:              [0, 1, 2, 3, 4, 5]

# Indexing — access one element
print(arr[0])     # 5 (first element)
print(arr[-1])    # 9 (last element)

# Slicing [start:stop:stride]
print(arr[1:4])   # array('i',[6,7,2])
print(arr[::2])   # every 2nd: [5,7,3]

# Looping
for element in arr:
    print(element, end=" ")
print()

# Loop with index
for i, val in enumerate(arr):
    print(f"arr[{i}] = {val}")
