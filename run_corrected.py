
import json
import time
import pandas as pd

from pathlib import Path
from src.validator import validate_translation
from src.corrector import correct_translation
from src.reasoner import classify


INPUT_PATH = Path(
    "results/neuro_symbolic_results.json"
)

OUTPUT_PATH = Path(
    "results/corrected_results.json"
)

VALID_LABELS = ["True", "False", "Unknown"]

with open(INPUT_PATH, encoding="utf-8") as f:
    original_results = json.load(f)

if OUTPUT_PATH.exists():
    with open(OUTPUT_PATH, encoding="utf-8") as f:
        results = json.load(f)
else:
    results = []

completed = {
    (row["model"], row["problem_id"])
    for row in results
}

start = time.perf_counter()


for row in original_results:

    model = row["model"]
    problem_id = row["problem_id"]
    expected = row["expected"]

    if (model, problem_id) in completed:
        print(
            f"{model} - Problem {problem_id}: "
            "already completed"
        )
        continue

    print("\n" + "=" * 60)
    print("Model:", model)
    print("Problem:", problem_id)
    print("Original prediction:", row["predicted"])

    problem_start = time.perf_counter()

    premises = row["natural_language_premises"]
    conclusion = row["natural_language_conclusion"]

    generated_premises = row["generated_premises"]
    generated_conclusion = row["generated_conclusion"]

    predicted = "ERROR"
    validation = {}
    final_validation = {}
    reasoning = {}
    initial_reasoning = {}
    correction = None
    correction_attempted = False
    normalization_applied = False
    error = None
    detected_errors = []

    try:

        # Step 1: Normalize and validate
        validation = validate_translation(
            generated_premises,
            generated_conclusion
        )

        normalization_applied = validation.get(
            "normalization_applied", False
        )

        detected_errors = list(
            validation.get("errors", [])
        )

        final_validation = validation

        print("Validation:", validation["valid"])
        print("Normalization:", normalization_applied)
        print("Detected errors:", detected_errors)

        # Step 2: Initial symbolic reasoning
        if validation["valid"]:

            reasoning = classify(
                validation["premises"],
                validation["conclusion"],
                timeout=10
            )

            initial_reasoning = reasoning.copy()

            predicted = reasoning["label"]

            print(
                "After normalization:",
                predicted
            )

            # Request correction only when
            # symbolic reasoning cannot classify
            if predicted not in VALID_LABELS:

                detected_errors.append(
                    f"Reasoning status: {predicted}"
                )

        # Step 3: One correction attempt
        if (
            not validation["valid"]
            or predicted not in VALID_LABELS
        ):

            correction_attempted = True

            print(
                "Requesting LLM correction...",
                flush=True
            )

            correction = correct_translation(
                premises=premises,
                conclusion=conclusion,
                generated_premises=(
                    validation["premises"]
                    or generated_premises
                ),
                generated_conclusion=(
                    validation["conclusion"]
                    or generated_conclusion
                ),
                errors=detected_errors,
                model=model
            )

            if correction["status"] == "SUCCESS":

                final_validation = validate_translation(
                    correction["premises"],
                    correction["conclusion"]
                )

                print(
                    "Correction valid:",
                    final_validation["valid"]
                )

                if final_validation["valid"]:

                    reasoning = classify(
                        final_validation["premises"],
                        final_validation["conclusion"],
                        timeout=10
                    )

                    predicted = reasoning["label"]

                else:
                    predicted = "VALIDATION_ERROR"

                    error = "; ".join(
                        final_validation["errors"]
                    )

            else:
                predicted = "CORRECTION_ERROR"

                error = correction.get("error")

    except Exception as e:

        predicted = "ERROR"
        error = str(e)

    elapsed = time.perf_counter() - problem_start

    correct = predicted == expected

    was_correct = row["predicted"] == expected

    improved = correct and not was_correct
    degraded = was_correct and not correct

    results.append({

        "problem_id": problem_id,

        "configuration":
            "LLM + Validation + Correction + Prover9/Mace4",

        "model": model,

        "expected": expected,

        "original_prediction": row["predicted"],

        "predicted": predicted,

        "correct": correct,

        "improved": improved,

        "degraded": degraded,

        "normalization_applied":
            normalization_applied,

        "initial_validation_passed":
            validation.get("valid", False),

        "detected_errors": detected_errors,

        "correction_attempted":
            correction_attempted,

        "correction_status":
            correction.get("status")
            if correction else None,

        "final_validation_passed":
            final_validation.get("valid", False),

        "natural_language_premises":
            premises,

        "natural_language_conclusion":
            conclusion,

        "gold_premises":
            row.get("gold_premises"),

        "gold_conclusion":
            row.get("gold_conclusion"),

        "original_premises":
            generated_premises,

        "original_conclusion":
            generated_conclusion,

        "final_premises":
            final_validation.get("premises"),

        "final_conclusion":
            final_validation.get("conclusion"),

        "correction_raw_output":
            correction.get("raw_output")
            if correction else None,

        "initial_reasoning":
            initial_reasoning,

        "positive_proof":
            reasoning.get("positive_proof"),

        "negative_proof":
            reasoning.get("negative_proof"),

        "positive_model":
            reasoning.get("positive_model"),

        "negative_model":
            reasoning.get("negative_model"),

        "time_seconds": round(elapsed, 2),

        "error": error

    })

    print("Expected:", expected)
    print("Final prediction:", predicted)
    print("Correct:", correct)
    print("Improved:", improved)
    print("Degraded:", degraded)
    print("Time:", round(elapsed, 2), "seconds")

    # Save intermediate results
    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(OUTPUT_PATH)

    completed.add((model, problem_id))


# Final evaluation

df = pd.DataFrame(results)

df.to_csv(
    "results/corrected_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("CORRECTED NEURO-SYMBOLIC BENCHMARK")
print("=" * 60)

for model in df["model"].unique():

    subset = df[df["model"] == model]

    accuracy = subset["correct"].mean() * 100

    original_accuracy = (
        subset["original_prediction"]
        == subset["expected"]
    ).mean() * 100

    coverage = subset["predicted"].isin(
        VALID_LABELS
    ).mean() * 100

    print("\nModel:", model)

    print("Total problems:", len(subset))

    print(
        "Correct predictions:",
        subset["correct"].sum()
    )

    print(
        "Original accuracy:",
        round(original_accuracy, 2), "%"
    )

    print(
        "Corrected accuracy:",
        round(accuracy, 2), "%"
    )

    print(
        "Accuracy improvement:",
        round(accuracy - original_accuracy, 2),
        "percentage points"
    )

    print("Coverage:", round(coverage, 2), "%")

    print(
        "Normalization applied:",
        subset["normalization_applied"].sum()
    )

    print(
        "Correction attempts:",
        subset["correction_attempted"].sum()
    )

    print(
        "Improved predictions:",
        subset["improved"].sum()
    )

    print(
        "Degraded predictions:",
        subset["degraded"].sum()
    )

    print("\nPrediction distribution:")
    print(subset["predicted"].value_counts())

    print("\nAccuracy per class:")
    print(
        subset.groupby("expected")["correct"].mean()
        * 100
    )

    print("\nConfusion matrix:")
    print(
        pd.crosstab(
            subset["expected"],
            subset["predicted"]
        )
    )

    print("\nIncorrect predictions:")
    print(
        subset.loc[
            ~subset["correct"],
            [
                "problem_id",
                "expected",
                "original_prediction",
                "predicted",
                "correction_attempted"
            ]
        ].to_string(index=False)
    )

print(
    "\nSession execution time:",
    round(time.perf_counter() - start, 2),
    "seconds"
)
