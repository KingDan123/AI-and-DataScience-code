class Animal:
    def __init__(self, species: str):
        self.species = species
        
    def make_sound(self):
        print("Some generic sound...")
        
    def breathe(self):
        print(f"{self.species} breathes")

class Mammal(Animal):
    def __init__(self, species: str):
        super().__init__(species)
        
    def nurse_young(self):
        print(f"{self.species} nurses young with milk")

class Dog(Mammal):
    def __init__(self):
        # Passes the specific dog taxonomy up to Mammal -> Animal
        super().__init__("Canis lupus familiaris")
        self.name = "Dog"
        
    def make_sound(self):  # OVERRIDE
        print("Woof! Woof!")

class Cat(Mammal):
    # Cat doesn't define __init__, so it automatically uses Mammal's __init__
    def make_sound(self):  # OVERRIDE
        print("Meow!")

# --- Execution ---

dog = Dog()

# Simply pass the string directly into the Cat constructor!
cat = Cat("Felis catus")


# Testing the Dog (Multilevel Inheritance working flawlessly)
dog.make_sound()    # Output: Woof! Woof! (Overridden)
dog.breathe()       # Output: Canis lupus familiaris breathes (Inherited from Animal)
dog.nurse_young()   # Output: Canis lupus familiaris nurses young with milk (Inherited from Mammal)

print("---")

# Testing the Cat
cat.make_sound()    # Output: Meow! (Overridden)
cat.breathe()       # Output: Felis catus breathes (Inherited from Animal)
