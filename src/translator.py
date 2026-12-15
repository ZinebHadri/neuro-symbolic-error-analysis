
import json
from src.llm import generate


def translate(premises, conclusion, model):
    """Translate a reasoning problem into Prover9 syntax."""

    prompt = """
You are a first-order logic translation expert.

Translate the following premises and conclusion
into valid Prover9 syntax.

Syntax rules:
- Universal quantifier: all x
- Existential quantifier: exists x
- Implication: ->
- Negation: -
- Conjunction: &
- Disjunction: |
- Biconditional: <->
- Use lowercase predicate names and constants.
- Use consistent predicate names.
- Explicitly quantify all variables.
- Do not add information.

Example:

Premises:
All humans are mortal.
Socrates is human.

Conclusion:
Socrates is mortal.

Expected JSON:
{
    "premises": [
        "all x (human(x) -> mortal(x))",
        "human(socrates)"
    ],
    "conclusion": "mortal(socrates)"
}

Return only valid JSON.
Do not include Markdown or explanations.
"""

    prompt += "\nPremises:\n"

    for i, premise in enumerate(premises, 1):
        prompt += f"{i}. {premise}\n"

    prompt += f"\nConclusion:\n{conclusion}\n"

    raw_output = generate(prompt, model)

    try:
        cleaned = raw_output.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.replace("```json", "")
            cleaned = cleaned.replace("```", "").strip()

        parsed = json.loads(cleaned)

        return {
            "status": "SUCCESS",
            "premises": parsed["premises"],
            "conclusion": parsed["conclusion"],
            "raw_output": raw_output
        }

    except (json.JSONDecodeError, KeyError) as e:
        return {
            "status": "FORMAT_ERROR",
            "raw_output": raw_output,
            "error": str(e)
        }
