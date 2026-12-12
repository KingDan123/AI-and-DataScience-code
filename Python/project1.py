def main():
    # Initialize the calculation counter (Bonus Task)
    calculation_count = 0
    
    # Task 1: Print a welcome message
    print("====================================")
    print("Welcome to the Simple Calculator!")
    print("====================================")
    
    # Task 2: Use a while loop to keep the calculator running
    while True:
        print("\nMenu of Operations:")
        print(" +  : Addition")
        print(" -  : Subtraction")
        print(" * : Multiplication")
        print(" /  : Division")
        print("exit: Quit the program")
        
        # Take operation choice from the user
        choice = input("\nChoose an operation or type 'exit': ").strip().lower()
        
        # Check if the user wants to exit
        if choice == 'exit':
            print("\nExiting the calculator...")
            # Task 6: Display total number of calculations performed at exit
            print(f"Total calculations performed: {calculation_count}")
            print("Goodbye!")
            break
            
        # Task 3: Validate the choice before asking for numbers
        if choice not in ['+', '-', '*', '/']:
            print("Invalid input! Please choose a valid operation (+, -, *, /) or type 'exit'.")
            continue
            
        # Get the two numbers from the user
        try:
            num1 = float(input("Enter the first number: "))
            num2 = float(input("Enter the second number: "))
        except ValueError:
            print("Error: Please enter valid numerical values.")
            continue

        # Task 3 & 4: Use if-elif-else to perform the operation and handle division by zero
        if choice == '+':
            result = num1 + num2
            print(f"\nResult: {num1} + {num2} = {result}")
            calculation_count += 1
            
        elif choice == '-':
            result = num1 - num2
            print(f"\nResult: {num1} - {num2} = {result}")
            calculation_count += 1
            
        elif choice == '*':
            result = num1 * num2
            print(f"\nResult: {num1} * {num2} = {result}")
            calculation_count += 1
            
        elif choice == '/':
            # Task 4: Handle division by zero using an if check
            if num2 == 0:
                print("\nError: Division by zero is not allowed.")
            else:
                result = num1 / num2
                print(f"\nResult: {num1} / {num2} = {result}")
                calculation_count += 1  # Only count successful calculations

        # Task 5: Results are displayed above, and the loop naturally prompts for the next calculation

# Only run the main() function if this script is being executed directly, not if it is being imported by another script(protect it).
# __name__ is a built-in variable in Python that gets set automatically.

# If you run a Python file directly (e.g., clicking run or typing python script.py in your terminal), Python sets __name__ to equal "__main__".

# Therefore, if __name__ == "__main__": translates to: "If this file is being run directly by the user, execute the code underneath it."

if __name__ == "__main__":
    main()
