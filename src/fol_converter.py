
import re

OPERATORS = {
    "∀": "all ",
    "∃": "exists ",
    "→": " -> ",
    "↔": " <-> ",
    "¬": "-",
    "∧": " & ",
    "∨": " | ",
    "≠": " != "
}

IDENTIFIER = r"[^\W\d][\w’'‘]*"


def encode_name(name):
    """Preserve identifier identity without naming collisions."""
    return name.encode("utf-8").hex()


def expand_xor(formula):
    """Expand XOR into negated logical equivalence."""

    def split_top_level(text, operator):
        depth = 0

        for i, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            elif depth == 0 and char == operator:
                return text[:i], text[i + 1:]

        return None

    formula = formula.strip()

    # Process nested parentheses
    parts = []
    i = 0

    while i < len(formula):

        if formula[i] == "(":

            depth = 1
            j = i + 1

            while j < len(formula) and depth:

                if formula[j] == "(":
                    depth += 1

                elif formula[j] == ")":
                    depth -= 1

                j += 1

            if depth:
                raise ValueError("Unbalanced parentheses")

            parts.append(
                "(" + expand_xor(formula[i + 1:j - 1]) + ")"
            )

            i = j

        else:
            parts.append(formula[i])
            i += 1

    text = "".join(parts)

    # Respect implication and biconditional precedence
    for operator in ["↔", "→"]:

        pair = split_top_level(text, operator)

        if pair:
            left, right = pair

            return (
                expand_xor(left)
                + operator
                + expand_xor(right)
            )

    # Expand exclusive disjunction
    pair = split_top_level(text, "⊕")

    if pair:
        left, right = pair

        left = expand_xor(left)
        right = expand_xor(right)

        return f"¬(({left}) ↔ ({right}))"

    return text


def convert_fol(formula):
    """Convert FOLIO formulas into Prover9 syntax."""

    formula = formula.strip().rstrip(".")

    # Expand XOR operators
    formula = expand_xor(formula)

    # Identify quantified variables
    variables = re.findall(
        rf"[∀∃]\s*({IDENTIFIER})",
        formula
    )

    variable_map = {
        name: f"x{i + 1}"
        for i, name in enumerate(dict.fromkeys(variables))
    }

    def replace_identifier(match):

        name = match.group()

        before = formula[:match.start()].rstrip()
        remaining = formula[match.end():].lstrip()

        # Quantifier declaration
        if before.endswith(("∀", "∃")):
            return variable_map[name]

        # Predicate or function
        if remaining.startswith("("):
            return "p_" + encode_name(name)

        # Quantified variable
        if name in variable_map:
            return variable_map[name]

        # Constant
        return "c_" + encode_name(name)

    # Convert identifiers
    converted = re.sub(
        IDENTIFIER,
        replace_identifier,
        formula
    )

    # Convert logical operators
    for old, new in OPERATORS.items():
        converted = converted.replace(old, new)

    # Detect unsupported characters
    if re.search(
        r"[^a-zA-Z0-9_\s(),.!<>=&|\-]",
        converted
    ):
        raise ValueError(
            f"Unsupported FOL syntax: {converted}"
        )

    # Normalize whitespace
    converted = re.sub(r"\s+", " ", converted)

    return converted.strip()


def convert_problem(problem):
    """Convert the reference FOL of a FOLIO problem."""

    return {
        "premises": [
            convert_fol(p)
            for p in problem["premises-FOL"]
        ],
        "conclusion": convert_fol(
            problem["conclusion-FOL"]
        )
    }
