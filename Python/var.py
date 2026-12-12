# LIST — ordered, mutable (changeable)
fruits = ["apple", "banana", "orange"]
print(f"first data:{fruits}")
fruits.append("grape")  
print(f"after append:{fruits}")
print(f"before edit:{fruits[0]}")
# add at end
fruits[0] = "mango"          # modify item
print(f"after edit:{fruits[0]}")
# TUPLE — ordered, immutable (fixed)
coordinates = (10.5, 20.3)   # can't change!

# DICTIONARY — key:value pairs, mutable
student = {
    "name": "Alice",
    "age": 20,
    "grade": "A"
}
print(student["name"])       # Alice

# SET — unordered, no duplicates
skills = {"Python", "Java", "Python"}
print(skills)                # {'Python','Java'}
