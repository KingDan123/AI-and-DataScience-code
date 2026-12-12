import unittest
class Calculator:
    def add(self, a, b):
        return a + b
    def subtract(self, a, b):
        return a - b
    def divide(self, a, b):
        if b == 0:
            raise ValueError("Cannot divide by zero!")
        return a / b
class TestCalculator(unittest.TestCase):
    def setUp(self):
        """Runs before EVERY test method"""
        self.calc = Calculator()
    def test_add_positive_numbers(self):
        result = self.calc.add(3, 5)
        self.assertEqual(result, 8)   # ✓ 3+5=8
    def test_add_negative_numbers(self):
        result = self.calc.add(-2, -3)
        self.assertEqual(result, -5)
    def test_subtract(self):
        self.assertEqual(self.calc.subtract(10,4), 6)
    def test_divide_by_zero_raises_error(self):
        with self.assertRaises(ValueError):
            self.calc.divide(5, 0)   # should raise ValueError
    def test_divide(self):
        self.assertEqual(self.calc.divide(10,5),2)

if __name__ == "__main__":
    unittest.main()
