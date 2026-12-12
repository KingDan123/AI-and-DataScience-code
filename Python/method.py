import json

class User:
    def __init__(self, username: str, email: str, role: str):
        self.username = username
        self.email = email
        self.role = role

    def __repr__(self):#method is a special (or "dunder") method used to define the official string representation of an object.
        return f"User(username='{self.username}', email='{self.email}', role='{self.role}')"

    # --- Alternative Constructors ---

    @classmethod
    def from_dict(cls, data: dict):
        """Constructs a User from a dictionary."""
        # You can do data validation or parsing here
        return cls(
            username=data.get("username"),
            email=data.get("email"),
            role=data.get("role", "Guest")  # Providing a default
        )

    @classmethod
    def from_json(cls, json_string: str):
        """Constructs a User from a JSON string."""
        data = json.loads(json_string)
        # We can leverage our other classmethod to avoid duplicating logic!
        return cls.from_dict(data)

    @classmethod
    def create_admin(cls, username: str, email: str):
        """A specialized constructor for a specific user type."""
        return cls(username=username, email=email, role="Admin")
# 1. Standard construction
user1 = User("johndoe", "john@example.com", "Member")

# 2. Construction from a dictionary (e.g., from a database or form)
user_data = {"username": "alice_dev", "email": "alice@dev.com", "role": "Developer"}
user2 = User.from_dict(user_data)

# 3. Construction from a JSON string (e.g., from an API response)
json_payload = '{"username": "bob_smith", "email": "bob@api.com"}'
user3 = User.from_json(json_payload)

# 4. Construction using a specialized helper
user4 = User.create_admin("boss_man", "boss@company.com")

print(user1)  # User(username='johndoe', email='john@example.com', role='Member')
print(user2)  # User(username='alice_dev', email='alice@dev.com', role='Developer')
print(user3)  # User(username='bob_smith', email='bob@api.com', role='Guest')
print(user4)  # User(username='boss_man', email='boss@company.com', role='Admin')