"""C5: C3 + semantic validation and one semantic correction."""

import argparse
import json
import time

import pandas as pd
import requests

from pathlib import Path
from src.corrector import correct_translation
from src.reasoner import classify
from src.semantic_validator import validate_semantics
from src.validator import validate_translation


INPUT_PATH = Path("results/corrected_results.json")
OUTPUT_PATH = Path("results/semantic_results.json")

VALID_LABELS = ["True", "False", "Unknown"]

SOLVER_CHECKS = [
    "positive_proof",
    "negative_proof",
    "positive_model",
    "negative_model"
]


def is_executable(reasoning):
    """Check that the solvers could read the formulas."""

    return all(
        reasoning.get(check) not in (None, "ERROR")
        for check in SOLVER_CHECKS
    )


def check_solvers():
    """Stop early if Prover9 or Mace4 is not available.

    Otherwise a missing executable would look like
    an unreadable formula and reject every revision.
    """

    result = classify(
        ["all x (human(x) -> mortal(x))", "human(socrates)"],
        "mortal(socrates)",
        timeout=10
    )

    if result["label"] != "True":
        raise SystemExit(
            f"Prover9/Mace4 check failed: {result}\n"
            "Check the paths in src/prover.py and src/mace.py."
        )


def run_problem(row):
    """Apply semantic validation to one C3 result.

    Expected labels and gold formulas are not used here.
    """

    model = row["model"]
    premises = row["natural_language_premises"]
    conclusion = row["natural_language_conclusion"]

    c3_premises = row["final_premises"]
    c3_conclusion = row["final_conclusion"]

    c3_reasoning = {
        check: row.get(check) for check in SOLVER_CHECKS
    }

    # By default, keep the C3 output.
    result = {
        "predicted": row["predicted"],
        "final_premises": c3_premises,
        "final_conclusion": c3_conclusion,
        "reasoning": c3_reasoning,
        "c3_executable": is_executable(c3_reasoning),
        "semantic_status": "NOT_ELIGIBLE",
        "semantic_validation": None,
        "semantic_correction_attempted": False,
        "revision_outcome": None,
        "revision_errors": [],
        "revised_premises": None,
        "revised_conclusion": None,
        "revision_raw_output": None,
        "error": row.get("error")
    }

    # Step 1: only formulas validated by C3 are checked
    if not row["final_validation_passed"]:
        return result

    result["error"] = None

    # Steps 2 and 3: back-translation and comparison
    try:
        semantics = validate_semantics(
            premises,
            conclusion,
            c3_premises,
            c3_conclusion,
            model
        )

    except requests.Timeout as e:
        result["semantic_status"] = "VALIDATOR_ERROR"
        result["error"] = str(e)
        return result

    result["semantic_validation"] = semantics

    if semantics["consistent"]:
        result["semantic_status"] = "CONSISTENT"
        return result

    result["semantic_status"] = "INCONSISTENT"

    # Step 4: one correction, with the same corrector as C3
    result["semantic_correction_attempted"] = True

    try:
        correction = correct_translation(
            premises=premises,
            conclusion=conclusion,
            generated_premises=c3_premises,
            generated_conclusion=c3_conclusion,
            errors=semantics["feedback"],
            model=model
        )

    except requests.Timeout as e:
        result["revision_outcome"] = "REJECTED_TIMEOUT"
        result["error"] = str(e)
        return result

    result["revision_raw_output"] = correction["raw_output"]

    if correction["status"] != "SUCCESS":
        result["revision_outcome"] = "REJECTED_FORMAT"
        result["error"] = correction.get("error")
        return result

    # Step 5: syntactic validation of the revision
    validation = validate_translation(
        correction["premises"],
        correction["conclusion"]
    )

    result["revised_premises"] = validation["premises"]
    result["revised_conclusion"] = validation["conclusion"]

    if not validation["valid"]:
        result["revision_outcome"] = "REJECTED_SYNTAX"
        result["revision_errors"] = validation["errors"]
        return result

    # Order and duplicates do not change the logic
    if (
        set(validation["premises"]) == set(c3_premises)
        and validation["conclusion"] == c3_conclusion
    ):
        result["revision_outcome"] = "UNCHANGED"
        return result

    # Step 6: symbolic reasoning
    reasoning = classify(
        validation["premises"],
        validation["conclusion"],
        timeout=10
    )

    if not is_executable(reasoning):
        result["revision_outcome"] = "REJECTED_SOLVER"
        result["revision_errors"] = [
            f"{check}: {reasoning[check]}"
            for check in SOLVER_CHECKS
        ]
        return result

    result["revision_outcome"] = "ADOPTED"
    result["predicted"] = reasoning["label"]
    result["final_premises"] = validation["premises"]
    result["final_conclusion"] = validation["conclusion"]
    result["reasoning"] = reasoning

    return result


def build_record(row, result, elapsed):
    """Add evaluation fields once the prediction is fixed."""

    expected = row["expected"]
    semantics = result["semantic_validation"] or {}
    checks = semantics.get("checks", [])

    correct = result["predicted"] == expected
    c3_correct = row["predicted"] == expected

    record = {
        "problem_id": row["problem_id"],
        "configuration":
            "LLM + Syntactic + Semantic Validation "
            "+ Prover9/Mace4",
        "model": row["model"],
        "expected": expected,
        "c3_prediction": row["predicted"],
        "predicted": result["predicted"],
        "correct": correct,
        "improved": correct and not c3_correct,
        "degraded": c3_correct and not correct,
        "c3_executable": result["c3_executable"],
        "semantic_status": result["semantic_status"],
        "semantic_errors_detected": sum(
            c["verdict"] in ("DIFFERENT", "MISSING")
            for c in checks
        ),
        "judge_errors": semantics.get("judge_errors", 0),
        "unmatched_formulas":
            semantics.get("unmatched_formulas", []),
        "semantic_correction_attempted":
            result["semantic_correction_attempted"],
        "revision_outcome": result["revision_outcome"],
        "revision_errors": result["revision_errors"],
        "natural_language_premises":
            row["natural_language_premises"],
        "natural_language_conclusion":
            row["natural_language_conclusion"],
        "gold_premises": row.get("gold_premises"),
        "gold_conclusion": row.get("gold_conclusion"),
        "c3_premises": row["final_premises"],
        "c3_conclusion": row["final_conclusion"],
        "back_translated_premises":
            semantics.get("back_translated_premises"),
        "back_translated_conclusion":
            semantics.get("back_translated_conclusion"),
        "semantic_checks": checks,
        "semantic_feedback": semantics.get("feedback", []),
        "revised_premises": result["revised_premises"],
        "revised_conclusion": result["revised_conclusion"],
        "revision_raw_output": result["revision_raw_output"],
        "final_premises": result["final_premises"],
        "final_conclusion": result["final_conclusion"],
        "time_seconds": round(elapsed, 2),
        "error": result["error"]
    }

    for check in SOLVER_CHECKS:
        record[check] = result["reasoning"].get(check)

    return record


def save(results):
    """Save a checkpoint without risking a partial file."""

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    temporary_path.replace(OUTPUT_PATH)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        help="run one model only, for example qwen2.5:7b"
    )

    parser.add_argument(
        "--limit",
        type=int,
        help="process at most N new problems, then stop"
    )

    args = parser.parse_args()

    check_solvers()

    with open(INPUT_PATH, encoding="utf-8") as f:
        c3_results = json.load(f)

    results = []

    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, encoding="utf-8") as f:
            results = json.load(f)

    completed = {
        (r["model"], r["problem_id"]) for r in results
    }

    pending = [
        row for row in c3_results
        if (row["model"], row["problem_id"]) not in completed
        and args.model in (None, row["model"])
    ][:args.limit]

    print(f"Completed: {len(completed)} / {len(c3_results)}")
    print(f"To process now: {len(pending)}")

    for row in pending:

        start = time.perf_counter()

        try:
            result = run_problem(row)

        except (
            requests.ConnectionError,
            requests.HTTPError
        ) as e:
            # Not a model failure: do not save it.
            raise SystemExit(
                f"Ollama is not available: {e}\n"
                "Progress is saved. Start Ollama, check that "
                "the model is installed, then run again."
            )

        record = build_record(
            row, result, time.perf_counter() - start
        )

        results.append(record)
        save(results)

        print(
            f'{record["model"]} - '
            f'Problem {record["problem_id"]}: '
            f'{record["semantic_status"]}, '
            f'errors={record["semantic_errors_detected"]}, '
            f'revision={record["revision_outcome"]}, '
            f'C3={record["c3_prediction"]} -> '
            f'C5={record["predicted"]} '
            f'(expected {record["expected"]}) '
            f'{record["time_seconds"]}s',
            flush=True
        )

    if not results:
        return

    df = pd.DataFrame(results)

    df.to_csv(
        "results/semantic_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    for model, group in df.groupby("model"):

        c3_accuracy = (
            group["c3_prediction"] == group["expected"]
        ).mean() * 100

        print(f"\n{model} ({len(group)} problems)")
        print(f"C3 accuracy: {c3_accuracy:.2f}%")
        print(f'C5 accuracy: {group["correct"].mean() * 100:.2f}%')
        print("Improved:", group["improved"].sum())
        print("Degraded:", group["degraded"].sum())

    if len(results) == len(c3_results):
        print("\nAll problems completed. Run: python analyze_c5.py")


if __name__ == "__main__":
    main()
