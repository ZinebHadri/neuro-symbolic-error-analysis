
from src.mace import find_model

formulas = [
    "all x (bird(x) -> has_wings(x))",
    "bird(tweety)",
    "can_fly(tweety)"
]

result = find_model(formulas)

print("Test 1:", result["status"])

formulas = [
    "all x (bird(x) -> has_wings(x))",
    "bird(tweety)",
    "-can_fly(tweety)"
]

result = find_model(formulas)

print("Test 2:", result["status"])
