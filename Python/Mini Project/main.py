# Import the student_utils module
import student_utils as utils

def main():
    # Create 5+ Student objects with varying grades
    students_list = [
        utils.Student("Alice Smith", "S101", [85, 92, 88]),
        utils.Student("Bob Jones", "S102", [55, 60, 58]),      # Failing average
        utils.Student("Charlie Brown", "S103", [95, 100, 98]), # Top student
        utils.Student("Diana Prince", "S104", [70, 75, 80]),
        utils.Student("Evan Wright", "S105", [40, 50, 45]),    # Failing average
        utils.Student("Fiona Gallagher", "S106", [88, 84, 91])
    ]

    print("=" * 50)
    print("         STUDENT GRADE MANAGEMENT SYSTEM         ")
    print("=" * 50)

    # 1. Display Class Roster and Averages
    print("\n--- Class Roster & Averages ---")
    for student in students_list:
        avg = student.compute_average()
        print(f"ID: {student.student_id} | Name: {student.name:<18} | Average: {avg:.2f}")

    print("-" * 50)

    # 2. Find and Display Top Student
    top_student = utils.get_top_student(students_list)
    if top_student:
        print(f"\n🏆 Top Student: {top_student.name} ({top_student.student_id})")
        print(f"   Average Grade: {top_student.compute_average():.2f}")
    
    print("-" * 50)

    # 3. Find and Display Failing Students
    failing_students = utils.get_failing_students(students_list)
    print(f"\n❌ Failing Students (Average < 60):")
    if failing_students:
        for student in failing_students:
            print(f"   - {student.name:<18} (ID: {student.student_id}) | Average: {student.compute_average():.2f}")
    else:
        print("   No students are currently failing.")
        
    print("=" * 50)

if __name__ == "__main__":
    main()
