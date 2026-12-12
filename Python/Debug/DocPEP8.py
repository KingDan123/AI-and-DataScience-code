"""
student_manager.py
==================
Module for managing student records in a TVET institution.

Author: Your Name | Date: 2024
"""
class Student:
    """
    Represents a student in the TVET system.

    Attributes:
        name (str): Full name of the student.
        student_id (str): Unique identifier.
        grades (list): List of numeric grade scores.

    Example:
        >>> s = Student("Alice", "S001")
        >>> s.add_grade(85)
        >>> print(s.compute_average())
        85.0
    """

    def __init__(self, name, student_id):
        """Initialize Student with name and ID."""
        self.name       = name
        self.student_id = student_id
        self.grades     = []

    def add_grade(self, grade):#snake_case
        """
        Add a grade to the student's record.

        Args:
            grade (float): Score between 0 and 100.

        Raises:
            ValueError: If grade is outside 0-100.
        """
        if not 0 <= grade <= 100:#whitespace
            raise ValueError(f"Invalid grade: {grade}")
        self.grades.append(grade)

    def compute_average(self):
        """Return average grade or 0 if no grades."""
        if not self.grades:
            return 0
        return sum(self.grades) / len(self.grades)
"""
=================================================
Excution
=================================================
"""
s = Student("Alice", "S001")
#test grade of 4 courses 
s.add_grade(85)
s.add_grade(72)
s.add_grade(91)
s.add_grade(83)
print(f"Student:{s.name} has an average of {s.compute_average()}")
