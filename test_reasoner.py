
from src.reasoner import classify

premises = [
    "all x (bird(x) -> has_wings(x))",
    "bird(tweety)"
]

tests = [
    {
        "name": "True example",
        "conclusion": "has_wings(tweety)",
        "expected": "True"
    },
    {
        "name": "False example",
        "conclusion": "-has_wings(tweety)",
        "expected": "False"
    },
    {
        "name": "Unknown example",
        "conclusion": "can_fly(tweety)",
        "expected": "Unknown"
    }
]

for test in tests:

    print("\n" + "=" * 50)
    print("Test:", test["name"])
    print("Conclusion:", test["conclusion"])

    result = classify(
        premises,
        test["conclusion"]
    )

    print("Expected:", test["expected"])
    print("Predicted:", result["label"])
    print("Details:", result)

    if result["label"] == test["expected"]:
        print("TEST PASSED")
    else:
        print("TEST FAILED")
