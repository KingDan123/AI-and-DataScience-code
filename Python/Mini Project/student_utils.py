class Student:
    def __init__(self, name: str, student_id: str, grades: list):
        self.name = name
        self.student_id = student_id
        self.grades = grades

    def compute_average(self) -> float:
        """Calculates and returns the average grade. Returns 0 if no grades exist."""
        if not self.grades:
            return 0.0
        return sum(self.grades) / len(self.grades)


def get_top_student(students: list) -> Student:
    """Returns the student object with the highest average grade."""
    if not students:
        return None
    
    # Uses python's max function, evaluating students by their compute_average() return value
    return max(students, key=lambda s: s.compute_average())


def get_failing_students(students: list) -> list:
    """Returns a list of students whose average grade is less than 60."""
    failing_list = []
    for student in students:
        if student.compute_average() < 60:
            failing_list.append(student)
    return failing_list
