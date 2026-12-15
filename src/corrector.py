
import json

from src.llm import generate


def correct_translation(
    premises,
    conclusion,
    generated_premises,
    generated_conclusion,
    errors,
    model
):
    """Repair a logical translation without gold labels."""

    prompt = """
You are a first-order logic and Prover9 expert.

Review and correct the generated logical formulas.

Preserve the exact meaning of the original
natural language statements.

Prover9 syntax:
- Universal quantifier: all x (formula)
- Existential quantifier: exists x (formula)
- Negation: -(formula)
- Implication: ->
- Conjunction: &
- Disjunction: |
- Biconditional: <->
- Exclusive OR: -((A) <-> (B))

Requirements:
- Use ASCII characters only.
- Use lowercase predicate names.
- Use x, y, z for quantified variables.
- Use constants that do not start with
  u, v, w, x, y or z.
- Use consistent predicate names and arities.
- Explicitly quantify all variables.
- Do not use arithmetic comparison operators.
- Represent numerical properties with predicates,
  for example rating_above_9(x).
- Do not omit premises.
- Do not introduce new facts.
- Do not force the conclusion to be true or false.
- Check parentheses carefully.

Example output:
{
    "premises": [
        "all x (human(x) -> mortal(x))",
        "human(socrates)"
    ],
    "conclusion": "mortal(socrates)"
}

Return only valid JSON.
"""

    payload = {
        "original_premises": premises,
        "original_conclusion": conclusion,
        "generated_premises": generated_premises,
        "generated_conclusion": generated_conclusion,
        "detected_errors": errors
    }

    prompt += "\nProblem:\n"

    prompt += json.dumps(
        payload,
        ensure_ascii=False,
        indent=2
    )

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

    except (
        json.JSONDecodeError,
        KeyError,
        TypeError
    ) as e:

        return {
            "status": "CORRECTION_ERROR",
            "error": str(e),
            "raw_output": raw_output
        }
