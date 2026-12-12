def retrieve_patient_age(patient_data, key):
    try:
        # Dangerous line that could fail if the key doesn't exist
        age = patient_data[key]
        return int(age)
    except KeyError:
        print(f"❌ Error: Key '{key}' does not exist in patient records.")
        return None
    except ValueError:
        print("❌ Error: Age value is not a valid numeric digit string.")
        return 0

# Test configuration
data = {"name": "Kebede", "age": "twenty-five"}
retrieve_patient_age(data, "age")  # Triggers ValueError cleanly
