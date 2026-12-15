
import json

from src.fol_converter import convert_problem
from src.reasoner import classify

with open(
    "data/folio_dev_30.json",
    encoding="utf-8"
) as f:
    dataset = json.load(f)

problem = dataset[0]

print("Original FOL:")
for premise in problem["premises-FOL"]:
    print(premise)

print("\nOriginal conclusion:")
print(problem["conclusion-FOL"])

converted = convert_problem(problem)

print("\nConverted premises:")
for premise in converted["premises"]:
    print(premise)

print("\nConverted conclusion:")
print(converted["conclusion"])

result = classify(
    converted["premises"],
    converted["conclusion"]
)

print("\nExpected:", problem["label"])
print("Predicted:", result["label"])
print("Details:", result)

if result["label"] == problem["label"]:
    print("TEST PASSED")
else:
    print("TEST FAILED")
