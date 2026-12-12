import math

class Shape:
    def area(self):
        pass   # placeholder — must override

class Circle(Shape):
    def __init__(self, radius):
        self.radius = radius
    def area(self):
        return math.pi * self.radius ** 2

class Rectangle(Shape):
    def __init__(self, length, width):
        self.length = length
        self.width  = width
    def area(self):
        return self.length * self.width

class Triangle(Shape):
    def __init__(self, base, height):
        self.base   = base
        self.height = height
    def area(self):
        return 0.5 * self.base * self.height


# POLYMORPHIC function — works on ANY Shape instance passed to it
def calculate_area(shape):
    return shape.area()


def main():
    print("=" * 40)
    print("      POLYMOPHIC AREA CALCULATOR       ")
    print("=" * 40)
    
    while True:
        print("\nChoose a shape to calculate:")
        print("1. Circle")
        print("2. Rectangle")
        print("3. Triangle")
        print("4. Exit")
        
        choice = input("Enter your choice (1-4): ").strip()
        
        if choice == '1':
            try:
                r = float(input("Enter circle radius: "))
                # Instantiate user's custom object
                selected_shape = Circle(r)
            except ValueError:
                print("❌ Invalid input. Please enter numbers only.")
                continue

        elif choice == '2':
            try:
                l = float(input("Enter rectangle length: "))
                w = float(input("Enter rectangle width: "))
                # Instantiate user's custom object
                selected_shape = Rectangle(l, w)
            except ValueError:
                print("❌ Invalid input. Please enter numbers only.")
                continue

        elif choice == '3':
            try:
                b = float(input("Enter triangle base: "))
                h = float(input("Enter triangle height: "))
                # Instantiate user's custom object
                selected_shape = Triangle(b, h)
            except ValueError:
                print("❌ Invalid input. Please enter numbers only.")
                continue

        elif choice == '4':
            print("\nGoodbye!")
            break
            
        else:
            print("❌ Invalid choice. Please select a number between 1 and 4.")
            continue

        # Polymorphism in action! 
        # The same function accepts whichever object was created above
        result = calculate_area(selected_shape)
        
        print("-" * 40)
        print(f"Shape Created: {type(selected_shape).__name__}")
        print(f"Calculated Area: {result:.2f}")
        print("-" * 40)

if __name__ == "__main__":
    main()
