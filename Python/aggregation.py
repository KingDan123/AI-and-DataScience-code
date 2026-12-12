class Product:
    def __init__(self, name, price, quantity):
        self.name     = name
        self.price    = price
        self.quantity = quantity
    def total_value(self):
        return self.price * self.quantity
# User-defined aggregation functions
def calculate_average_price(products):
    if not products:
        return 0
    total = sum(p.price for p in products)
    return total / len(products)
def find_most_valuable(products):
    return max(products, key=lambda p: p.total_value())
def total_inventory_value(products):
    return sum(p.total_value() for p in products)
# Test
inventory = [
    Product("Laptop",  25000, 10),
    Product("Phone",    8000, 25),
    Product("Tablet",  12000, 15),
]
print(f"Avg price: {calculate_average_price(inventory):.2f}")
top = find_most_valuable(inventory)
print(f"Most valuable: {top.name} ({top.total_value()})")
print(f"Total value: {total_inventory_value(inventory)}")
