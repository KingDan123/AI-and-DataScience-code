import unittest

# The code under test
def add_bonus(salary, rating):
    return salary + 500 if rating == "Excellent" else salary

# The automated test suite
class TestSalaryLogic(unittest.TestCase):
    def test_excellent_rating(self):
        #                function (Salary,Rating),Expected Output       
        self.assertEqual(add_bonus(3000, "Excellent"), 3500)
        
    def test_standard_rating(self):
        self.assertEqual(add_bonus(3000, "Good"), 3000)

# Run tests automatically
if __name__ == '__main__':
    unittest.main(exit=False)
