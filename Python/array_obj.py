# The Blueprint
class Product:
    def __init__(self, name, price): #initializer method(often called a constructor)
        self.name = name    # Property 1
        self.price = price  # Property 2

# Creating a single object
single_product = Product("Coffee", 3.50)

# Using the single object
print(f"Single Product: {single_product.name} costs ${single_product.price}")

# Output: Single Product: Coffee costs $3.50
# 1. Create a list filled with Product objects 
inventory = [ Product("Laptop", 800),
              Product("Phone", 500),
              Product("Headphones", 150) ]

print("--- Using the List of Objects ---") 
# 2. Accessing a specific object using its index
first_item = inventory[1] 

print(f"The first item in inventory is a {first_item.name}.") # Output: The first item in inventory is a Laptop. 

# 3. Looping through the list to use all objects 

for item in inventory: 
           print(f"Item: {item.name:<12} | Price: ${item.price}")
