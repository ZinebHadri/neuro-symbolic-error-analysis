import json
import re

from src.llm import generate


# The semantic validator never receives gold formulas
# or expected labels. Its inputs are limited to the
# original sentences and the formulas produced by C3.

BACK_TRANSLATION_PROMPT = """
You are a first-order logic expert.

Translate a Prover9 formula into one plain
English sentence.

Syntax:
- all x (...): for every x
- exists x (...): there is at least one x
- A -> B: if A then B
- A <-> B: A if and only if B
- -: not
- &: and
- |: or (not exclusive)

Rules:
- Describe exactly what the formula states.
- Preserve the direction of implications.
- Preserve quantifiers and negations.
- Keep every name exactly as written.
- Do not correct the formula, even if it is
  surprising or false in the real world.

Examples:
Formula: cat(tom)
Sentence: Tom is a cat.

Formula: all x (cat(x) -> meows(x))
Sentence: For every x, if x is a cat, then x meows.

Formula: all x (fish(x) -> -meows(x))
Sentence: For every x, if x is a fish, then x does not meow.

Formula: exists x (cat(x) & black(x))
Sentence: There is at least one x that is a cat and is black.

Formula: chases(tom, jerry)
Sentence: Tom chases Jerry.

Return only the English sentence.
"""


COMPARISON_PROMPT = """
You are an expert in natural language semantics.

Decide whether TEXT B has the same meaning as TEXT A.

These forms all have the SAME meaning:
- "All A are B"
- "If someone is A, then they are B"
- "For every x, if x is A, then x is B"

These changes make the meaning DIFFERENT:
- "All A are B" becomes "All B are A"
- "all" becomes "some", or "some" becomes "all"
- a negation is added or removed
- "or" becomes "and", or "and" becomes "or"
- a statement about one named person becomes a
  statement about everyone
- the roles of two people or objects are swapped
- an important part of TEXT A is absent

Ignore differences in wording, style and tense.
Do not use external knowledge.

Example 1:
TEXT A: All cats meow.
TEXT B: For every x, if x is a cat, then x meows.
Answer:
{
    "reason": "Both go from cat to meows.",
    "verdict": "EQUIVALENT"
}

Example 2:
TEXT A: All cats meow.
TEXT B: For every x, if x meows, then x is a cat.
Answer:
{
    "reason": "A goes from cat to meows, B goes from meows to cat.",
    "verdict": "DIFFERENT"
}

Example 3:
TEXT A: If Anna is tired, then Anna sleeps.
TEXT B: For every x, if x is tired, then x sleeps.
Answer:
{
    "reason": "A is about Anna only, B is about everyone.",
    "verdict": "DIFFERENT"
}

Example 4:
TEXT A: Some cats are black.
TEXT B: There is at least one x that is a cat and is black.
Answer:
{
    "reason": "Both say that a black cat exists.",
    "verdict": "EQUIVALENT"
}

Return only valid JSON, with the reason first.
"""

VERDICTS = ["EQUIVALENT", "DIFFERENT"]

STOP_WORDS = set(
    "a an the all every everyone everything some someone "
    "something there is are was were be been has have had do "
    "does did not no nor neither if then than and or either "
    "both who which that this these those they them their he "
    "she it its his her of in on at to for from by with as "
    "least one person people any x y z".split()
)


def parse_json(raw_output):
    """Parse a JSON answer, with or without Markdown."""

    cleaned = raw_output.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "")
        cleaned = cleaned.replace("```", "").strip()

    return json.loads(cleaned)


def content_words(text):
    """Extract comparable words from a sentence or formula."""

    # Separate CamelCase and snake_case predicate names
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[^\W_]+", text.lower())

    # Five letters are enough to match simple inflections
    return {
        word[:5].rstrip("s") for word in words
        if word not in STOP_WORDS
    }


def match_formulas(sentence, formulas):
    """Find the formulas that cover one sentence.

    The LLM may split, merge or reorder sentences, so
    formula i does not always correspond to sentence i.
    The first index is the best match. The next ones
    cover words that are still missing, at most two.
    """

    remaining = content_words(sentence)
    words = [content_words(f) for f in formulas]
    matched = []

    while remaining and len(matched) < 3:

        candidates = [
            i for i in range(len(formulas))
            if i not in matched
        ]

        if not candidates:
            break

        # Prefer new words, then formulas without extra words
        best = max(
            candidates,
            key=lambda i: (
                len(words[i] & remaining),
                -len(words[i] - content_words(sentence))
            )
        )

        if not words[best] & remaining:
            break

        matched.append(best)
        remaining -= words[best]

    return matched


def back_translate(formula, model):
    """Translate one formula into English.

    The original sentence is deliberately not provided.
    """

    prompt = (
        BACK_TRANSLATION_PROMPT
        + f"\nFormula: {formula}\nSentence:"
    )

    return " ".join(generate(prompt, model).split())


def compare_meaning(sentence, text, model):
    """Compare an original sentence with a back-translation."""

    prompt = (
        COMPARISON_PROMPT
        + f"\nTEXT A: {sentence}\nTEXT B: {text}\nAnswer:"
    )

    raw_output = generate(prompt, model)

    try:
        parsed = parse_json(raw_output)
        verdict = str(parsed["verdict"]).strip().upper()

        if verdict not in VERDICTS:
            raise ValueError(f"Unknown verdict: {verdict}")

        reason = str(parsed.get("reason", ""))

    except (
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError
    ) as e:

        # An unusable answer is recorded separately.
        # It never triggers a correction.
        verdict = "JUDGE_ERROR"
        reason = str(e)

    return {
        "verdict": verdict,
        "reason": reason,
        "raw_output": raw_output
    }


def check_sentence(sentence, formulas, texts, model):
    """Check that the formulas express one sentence."""

    matched = match_formulas(sentence, formulas)

    if not matched:
        return {
            "sentence": sentence,
            "verdict": "MISSING",
            "matched": [],
            "reason": "No formula mentions this sentence.",
            "raw_output": None
        }

    # First the best formula alone, then together with the
    # complementary ones, in case the sentence was split.
    groups = [matched[:1]]

    if len(matched) > 1:
        groups.append(sorted(matched))

    first = None

    for group in groups:

        answer = compare_meaning(
            sentence, " ".join(texts[i] for i in group), model
        )

        check = {
            "sentence": sentence,
            "matched": [i + 1 for i in group],
            **answer
        }

        if check["verdict"] == "EQUIVALENT":
            return check

        first = first or check

    return first


def validate_semantics(
    premises,
    conclusion,
    formal_premises,
    formal_conclusion,
    model
):
    """Detect meaning differences between text and FOL."""

    premise_texts = [
        back_translate(formula, model)
        for formula in formal_premises
    ]

    conclusion_text = back_translate(
        formal_conclusion, model
    )

    checks = []

    for i, premise in enumerate(premises, 1):

        check = check_sentence(
            premise, formal_premises, premise_texts, model
        )

        check["role"] = f"Premise {i}"
        checks.append(check)

    checks.append({
        "sentence": conclusion,
        "matched": [1],
        **compare_meaning(conclusion, conclusion_text, model),
        "role": "Conclusion"
    })

    matched = {
        i
        for check in checks[:-1]
        for i in check["matched"]
    }

    # Possible added facts. Recorded only: matching is
    # based on shared words, so this is weak evidence.
    unmatched = [
        i for i in range(1, len(formal_premises) + 1)
        if i not in matched
    ]

    errors = [
        check for check in checks
        if check["verdict"] in ("DIFFERENT", "MISSING")
    ]

    return {
        "consistent": len(errors) == 0,
        "checks": checks,
        "back_translated_premises": premise_texts,
        "back_translated_conclusion": conclusion_text,
        "unmatched_formulas": unmatched,
        "judge_errors": sum(
            check["verdict"] == "JUDGE_ERROR"
            for check in checks
        ),
        "feedback": build_feedback(
            errors,
            formal_premises,
            premise_texts,
            formal_conclusion,
            conclusion_text
        )
    }


def build_feedback(
    errors,
    formal_premises,
    premise_texts,
    formal_conclusion,
    conclusion_text
):
    """Describe semantic errors for the existing corrector."""

    feedback = []

    for error in errors:

        message = (
            f'{error["role"]}: semantic error '
            f'({error["verdict"]}). '
            f'Original sentence: "{error["sentence"]}". '
        )

        if error["role"] == "Conclusion":

            message += (
                f"Current formula: {formal_conclusion} "
                f'which means: "{conclusion_text}". '
            )

        else:

            for i in error["matched"]:
                message += (
                    "Current formula: "
                    f"{formal_premises[i - 1]} "
                    f'which means: "{premise_texts[i - 1]}". '
                )

        message += f'Problem: {error["reason"]}'
        feedback.append(message)

    return feedback
