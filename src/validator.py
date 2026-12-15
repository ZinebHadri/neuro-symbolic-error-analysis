
import re

OPERATORS = {
    "∀": "all ",
    "∃": "exists ",
    "¬": "-",
    "∧": " & ",
    "∨": " | ",
    "→": " -> ",
    "↔": " <-> ",
    "⇒": " -> ",
    "⇔": " <-> ",
    "≠": " != ",
    "−": "-"
}


def normalize_formula(formula):
    """Normalize common formatting errors."""

    formula = formula.strip().rstrip(".")

    for old, new in OPERATORS.items():
        formula = formula.replace(old, new)

    formula = re.sub(
        r"\b(?:neg|not)\s*\(",
        "-(",
        formula
    )

    formula = re.sub(r"\s+", " ", formula)

    return formula.strip()


def validate_formula(formula):
    """Perform preliminary structural validation."""

    errors = []

    if not isinstance(formula, str):
        return ["Formula must be a string"]

    if not formula.strip():
        return ["Empty formula"]

    if not formula.isascii():
        errors.append("Non-ASCII characters")

    if "⊕" in formula:
        errors.append("Unsupported XOR operator")

    # Check balanced parentheses
    depth = 0

    for char in formula:

        if char == "(":
            depth += 1

        elif char == ")":
            depth -= 1

        if depth < 0:
            errors.append("Unbalanced parentheses")
            break

    if depth != 0:
        errors.append("Unbalanced parentheses")

    # Check quantified variable names
    for variable in re.findall(
        r"\b(?:all|exists)\s+(\w+)",
        formula
    ):
        if not re.fullmatch(r"[u-z]\w*", variable):
            errors.append(
                f"Suspicious quantified variable: {variable}"
            )

    # Check missing quantifier variables
    if re.search(
        r"\b(?:all|exists)\s*(?:\(|$)",
        formula
    ):
        errors.append("Missing quantified variable")

    # Check unsupported comparison operators
    comparison_check = formula.replace("<->", "")
    comparison_check = comparison_check.replace("->", "")

    if "<" in comparison_check or ">" in comparison_check:
        errors.append("Unsupported comparison operator")

    # Check unsupported negation
    if re.search(
        r"\b(?:neg|not)\s*\(",
        formula
    ):
        errors.append("Unsupported negation syntax")

    # Reject unexpected solver commands
    if re.search(
        r"\b(?:formulas|end_of_list|assign|set|clear)\s*\(",
        formula
    ):
        errors.append("Unexpected solver command")

    # Check unexpected internal periods
    if "." in formula:
        errors.append("Unexpected internal period")

    # Check unsupported characters
    if re.search(
        r"[^a-zA-Z0-9_\s(),!<>=&|\-]",
        formula
    ):
        errors.append("Unsupported characters")

    return list(dict.fromkeys(errors))


def validate_translation(premises, conclusion):
    """Normalize and validate a complete FOL translation."""

    if not isinstance(premises, list) or not premises:
        return {
            "valid": False,
            "errors": ["Invalid premises structure"],
            "premises": [],
            "conclusion": "",
            "normalization_applied": False
        }

    if not all(isinstance(p, str) for p in premises):
        return {
            "valid": False,
            "errors": ["Non-string premise"],
            "premises": [],
            "conclusion": "",
            "normalization_applied": False
        }

    if not isinstance(conclusion, str):
        return {
            "valid": False,
            "errors": ["Invalid conclusion"],
            "premises": [],
            "conclusion": "",
            "normalization_applied": False
        }

    normalized_premises = [
        normalize_formula(p)
        for p in premises
    ]

    normalized_conclusion = normalize_formula(
        conclusion
    )

    errors = []

    for i, premise in enumerate(
        normalized_premises, 1
    ):
        for error in validate_formula(premise):
            errors.append(f"Premise {i}: {error}")

    for error in validate_formula(
        normalized_conclusion
    ):
        errors.append(f"Conclusion: {error}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "premises": normalized_premises,
        "conclusion": normalized_conclusion,
        "normalization_applied": (
            normalized_premises != premises
            or normalized_conclusion != conclusion
        )
    }
