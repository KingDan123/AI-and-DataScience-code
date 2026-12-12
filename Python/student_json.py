import json

class User:
    def __init__(self, name, rollno, marks):
        self.name = name
        self.rollno = rollno
        self.marks = marks 

    # --- Alternative Constructors ---

    @classmethod
    def from_dict(cls, data):
        """Constructs a User from a dictionary."""
        # You can do data validation or parsing here
        return cls(data["name"],data["rollno"],data["marks"])

    @classmethod
    def from_json(cls, json_string):
        """Constructs a User from a JSON string."""
        data = json.loads(json_string)
        user_objects=[]
        for s in data:
            user_objects.append(cls.from_dict(s))
        return user_objects

    def avg(self):
        """A specialized constructor for a specific user type."""
        return sum(self.marks)/len(self.marks) if self.marks else 0.00

# 3. Construction from a JSON string (e.g., from an API response)
json_payload = """
[
{"name": "smith", "rollno": 101,"marks":[80,88,92]},
{"name": "bob", "rollno": 102,"marks":[90,72,82]},
{"name": "Abel", "rollno": 103,"marks":[75,88,82]},
{"name": "haile", "rollno": 104,"marks":[]}
]
"""
user3 = User.from_json(json_payload)

print("*"*50)
print("student roster")

for s in user3:
    print(f"Student Name: {s.name}")
    print(f"rollno: {s.rollno}")
    print(f"marks: {s.marks}")
    print(f"Avarage:{s.avg():.2f}")
    print ("-------------------------------")
