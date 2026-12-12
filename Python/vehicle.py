# The Parent Class
class Vehicle:
    def __init__(self, brand: str, fuel_type: str):
        self.brand = brand
        self.fuel_type = fuel_type

    def start_engine(self):
        return f"The {self.brand}'s engine purrs to life."

# The Child Class (inherits from Vehicle)
class Car(Vehicle):
    def __init__(self, brand: str, fuel_type: str, doors: int):
        # super() links the child to the parent's __init__
        super().__init__(brand, fuel_type) 
        self.doors = doors  # Unique child attribute

    # Unique child behavior
    def open_trunk(self):
        return "Trunk is open. Ready for luggage!"

# --- Execution ---
my_car = Car("Toyota", "Hybrid", 4)

# Using an inherited method from the Parent
print(my_car.start_engine())  # Output: The Toyota's engine purrs to life.

# Using a unique method from the Child
print(my_car.open_trunk())    # Output: Trunk is open. Ready for luggage!
