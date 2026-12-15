
from src.validator import validate_translation
from src.reasoner import classify

premises = [
    "∀x (human(x) → mortal(x))",
    "human(socrates)"
]

conclusion = "mortal(socrates)"

result = validate_translation(
    premises,
    conclusion
)

print("Validation:", result)

if result["valid"]:

    reasoning = classify(
        result["premises"],
        result["conclusion"]
    )

    print("Predicted:", reasoning["label"])

else:

    print("Detected errors:", result["errors"])
