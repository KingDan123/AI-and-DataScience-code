import array

my_array = array.array('i', [10, 20, 30, 40])
# Index positions:            0   1   2   3

print("--- Python Array Example ---")
print(f"Original array: {my_array}")
print(f"Readable list view: {my_array.tolist()}")

#You can append, but it MUST be the same type (integer)
my_array.append(50)
print(f"After append:   {my_array.tolist()}")

#CRITICAL DIFFERENCE: This will crash!
try:
    print("\nTrying to insert a string into the integer array...")
    my_array[1] = "Hello"  # Throws a TypeError
except TypeError as e:
    print(f"❌ Error caught successfully: {e}")
    print("Explanation: Arrays enforce data type homogeneity. You cannot put a string in an integer array.")



# Access the first element (Index 0)
print(my_array[0])  # Output: 10

# Access the third element (Index 2)
print(my_array[2])  # Output: 30

# Access the absolute last element
print(my_array[-1])  # Output: 50

# Access the second to last element
print(my_array[-2])  # Output: 40

# Access elements from index 1 up to (but not including) index 4
sub_array = my_array[1:4]
print(sub_array.tolist())  # Output: [20, 30, 40]

# Shortcut: Omit 'start' to grab everything from the beginning up to an index
print(my_array[:3].tolist())  # Output: [10, 20, 30]

# Shortcut: Omit 'stop' to grab everything from a specific index to the very end
print(my_array[2:].tolist())  # Output: [30, 40, 50]

