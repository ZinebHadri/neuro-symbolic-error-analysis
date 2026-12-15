
from src.llm import generate


def predict_direct(premises, conclusion, model):
    """Predict a logical label without symbolic reasoning."""

    prompt = """
You are a logical reasoning expert.

Determine whether the conclusion follows from
the given premises.

Rules:
- True: the conclusion logically follows.
- False: the negation of the conclusion logically follows.
- Unknown: neither the conclusion nor its negation
  logically follows.

Use only the provided premises.
Do not use external knowledge.

Return exactly one label:
True, False, or Unknown.

Do not provide explanations.
"""

    prompt += "\nPremises:\n"

    for i, premise in enumerate(premises, 1):
        prompt += f"{i}. {premise}\n"

    prompt += f"\nConclusion:\n{conclusion}\n"
    prompt += "\nLabel:"

    raw_output = generate(prompt, model)

    normalized = raw_output.strip().lower().rstrip(".")

    mapping = {
        "true": "True",
        "false": "False",
        "unknown": "Unknown",
        "uncertain": "Unknown"
    }

    return {
        "label": mapping.get(normalized, "FORMAT_ERROR"),
        "raw_output": raw_output
    }
