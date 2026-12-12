import unittest

class Student:
    def __init__(self, name, student_id):
        self.name, self.student_id = name, student_id
        self.grades = []
    def add_grade(self, grade):
        if not 0 <= grade <= 100:
            raise ValueError("Grade must be 0–100")
        self.grades.append(grade)
    def compute_average(self):
        return sum(self.grades)/len(self.grades) if self.grades else 0
class TestStudent(unittest.TestCase):
    def setUp(self):
        self.student = Student("Alice", "S001")
    def test_initial_state(self):
        self.assertEqual(self.student.name, "Alice")
        self.assertEqual(self.student.grades, [])
    def test_add_valid_grade(self):
        self.student.add_grade(85)
        self.assertIn(85, self.student.grades)
    def test_invalid_grade_raises_error(self):
        with self.assertRaises(ValueError):
            self.student.add_grade(150)
    def test_average_with_grades(self):
        self.student.add_grade(80)
        self.student.add_grade(90)
        self.assertAlmostEqual(self.student.compute_average(), 85.0)
    def test_average_empty_grades(self):
        self.assertEqual(self.student.compute_average(), 0)
if __name__ == "__main__":
    # verbosity=2 outputs detailed, descriptive method line results to the console
    unittest.main(verbosity=2)
