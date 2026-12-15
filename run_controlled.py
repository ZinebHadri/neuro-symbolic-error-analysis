
import json
import time
import pandas as pd

from pathlib import Path
from src.reasoner import classify


INPUT_PATH = Path(
    "results/neuro_symbolic_results.json"
)

OUTPUT_PATH = Path(
    "results/controlled_results.json"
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

    premises = row.get("generated_premises")
    conclusion = row.get("generated_conclusion")

    reasoning = {}
    predicted = "ERROR"
    error = None
    solver_replayed = False

    try:

        # Preserve translation failures from C2
        if row.get("translation_status") != "SUCCESS":

            predicted = row["predicted"]
            error = row.get("error")

        elif (
            not isinstance(premises, list)
            or not all(
                isinstance(p, str) and p.strip()
                for p in premises
            )
            or not isinstance(conclusion, str)
            or not conclusion.strip()
        ):

            predicted = row["predicted"]
            error = row.get(
                "error"
            ) or "Invalid translation structure"

        else:

            # Replay original formulas without
            # normalization or LLM correction

            solver_replayed = True

            reasoning = classify(
                premises,
                conclusion,
                timeout=10
            )

            predicted = reasoning["label"]

    except Exception as e:

        predicted = "ERROR"
        error = str(e)

    elapsed = time.perf_counter() - problem_start

    correct = predicted == expected

    original_correct = (
        row["predicted"] == expected
    )

    improved = correct and not original_correct

    degraded = original_correct and not correct

    results.append({

        "problem_id": problem_id,

        "configuration": "C2 Controlled",

        "model": model,

        "expected": expected,

        "original_prediction": row["predicted"],

        "predicted": predicted,

        "correct": correct,

        "improved": improved,

        "degraded": degraded,

        "prediction_changed": (
            predicted != row["predicted"]
        ),

        "solver_replayed": solver_replayed,

        "generated_premises": premises,

        "generated_conclusion": conclusion,

        "positive_proof":
            reasoning.get("positive_proof"),

        "negative_proof":
            reasoning.get("negative_proof"),

        "positive_model":
            reasoning.get("positive_model"),

        "negative_model":
            reasoning.get("negative_model"),

        "original_translation_time":
            row.get("translation_time", 0),

        "reasoning_time": round(elapsed, 2),

        "error": error

    })

    print("Expected:", expected)
    print("Controlled prediction:", predicted)
    print("Correct:", correct)
    print("Improved:", improved)
    print("Degraded:", degraded)
    print("Time:", round(elapsed, 2), "seconds")

    # Atomic checkpoint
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
    "results/controlled_results.csv",
    index=False,
    encoding="utf-8-sig"
)


print("\n" + "=" * 60)
print("CONTROLLED NEURO-SYMBOLIC BENCHMARK")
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
        "Controlled accuracy:",
        round(accuracy, 2), "%"
    )

    print(
        "Accuracy difference:",
        round(accuracy - original_accuracy, 2),
        "percentage points"
    )

    print("Coverage:", round(coverage, 2), "%")

    print(
        "Changed predictions:",
        subset["prediction_changed"].sum()
    )

    print(
        "Improved predictions:",
        subset["improved"].sum()
    )

    print(
        "Degraded predictions:",
        subset["degraded"].sum()
    )

    print(
        "Solver replays:",
        subset["solver_replayed"].sum()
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

    print("\nChanged predictions:")

    print(
        subset.loc[
            subset["prediction_changed"],
            [
                "problem_id",
                "expected",
                "original_prediction",
                "predicted"
            ]
        ].to_string(index=False)
    )


print(
    "\nSession execution time:",
    round(time.perf_counter() - start, 2),
    "seconds"
)
