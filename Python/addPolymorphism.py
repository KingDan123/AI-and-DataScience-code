class NumberWrapper:
    def __init__(self, value: int):
        self.value = value
    # This magic method redefines what the '+' symbol does
    def __add__(self, other):
        return self.value + other.value
class StringWrapper:
    def __init__(self, value: str):
        self.value = value
    # The SAME symbol (+), but customized for string combination
    def __add__(self, other):
        return self.value + other.value
# --- Execution and Demonstration of Polymorphism ---
# 1. Behavior with Numbers
num1 = NumberWrapper(1)
num2 = NumberWrapper(2)
# Using '+' triggers NumberWrapper.__add__
math_result = num1 + num2  
# 2. Behavior with Strings
str1 = StringWrapper('a')
str2 = StringWrapper('b')
# Using the EXACT SAME '+' symbol triggers StringWrapper.__add__
text_result = str1 + str2  
# --- Displaying the Results ---
print("=" * 50)
print("       POLYMORPHISM IN CLASS OPERATORS          ")
print("=" * 50)
print(f"num1 + num2 = {math_result}   (Mathematical Addition)")
print(f"str1 + str2 = '{text_result}'  (String Concatenation)")
print("=" * 50)
print("CONCLUSION: Same '+' symbol, entirely different outcomes!")
