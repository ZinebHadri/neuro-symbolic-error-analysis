
from src.prover import prove
from src.mace import find_model


def classify(premises, conclusion, timeout=10):
    """Classify a logical reasoning problem."""

    conclusion = conclusion.strip().rstrip(".")
    negation = f"-({conclusion})"

    # Step 1: Prove the conclusion
    positive = prove(premises, conclusion, timeout)

    # Step 2: Prove its negation
    negative = prove(premises, negation, timeout)

    # Step 3: Search for satisfying models
    model_positive = find_model(
        premises + [conclusion], timeout
    )

    model_negative = find_model(
        premises + [negation], timeout
    )

    pos_proved = positive["status"] == "PROVED"
    neg_proved = negative["status"] == "PROVED"

    pos_model = model_positive["status"] == "MODEL_FOUND"
    neg_model = model_negative["status"] == "MODEL_FOUND"

    # Step 4: Determine the final label
    if pos_proved and neg_proved:
        label = "INCONSISTENT"

    elif pos_proved and neg_model:
        label = "SOLVER_CONFLICT"

    elif neg_proved and pos_model:
        label = "SOLVER_CONFLICT"

    elif pos_proved and pos_model:
        label = "True"

    elif neg_proved and neg_model:
        label = "False"

    elif pos_model and neg_model:
        label = "Unknown"

    else:
        label = "UNRESOLVED"

    return {
        "label": label,
        "positive_proof": positive["status"],
        "negative_proof": negative["status"],
        "positive_model": model_positive["status"],
        "negative_model": model_negative["status"]
    }
