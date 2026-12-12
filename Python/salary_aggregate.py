class Employee:
    def __init__(self,name,salary,tax_rate):
        self.name=name
        self.salary=salary
        self.tax_rate=tax_rate
    def taxation(self):
        return self.salary * self.tax_rate
    def total_annual_salary(self):
        return (self.salary - self.taxation())* 12

def report(employees):
    print("------------------ Payrol Report ----------")
    for emp in employees:
        tax=emp.taxation()
        annual=emp.total_annual_salary()
        print(f"Name: {emp.name}")
        print(f"Salary: {emp.salary}")
        print(f"Taxation: {tax} ({emp.tax_rate} Rate)")
        print(f"Annual_salary: {annual}")
        print(50*"=")
data=[
    Employee("Abebe",15000,0.15),
    Employee("Selam",22000,0.30),
    Employee("Rahel",35000,0.35)
    ]
report(data)
