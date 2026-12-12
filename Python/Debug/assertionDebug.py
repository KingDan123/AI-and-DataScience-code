def calculate_inventory_density(weight_kg, volume_m3):
    # Enforce design assumptions before doing mathematics
    assert weight_kg >= 0, "Security Violation: Weight metrics cannot be negative!"
    assert volume_m3 > 0, "Division Warning: Volume footprint must exceed absolute zero!"
    
    return weight_kg / volume_m3

# This run will instantly raise an AssertionError and stop executing safely
calculate_inventory_density(150, -5)
