
import json
import time
import pandas as pd

from pathlib import Path
from src.llm import MODELS
from src.translator import translate
from src.reasoner import classify


DATA_PATH = Path("data/folio_dev_30.json")
RESULTS_PATH = Path("results/neuro_symbolic_results.json")

VALID_LABELS = ["True", "False", "Unknown"]

with open(DATA_PATH, encoding="utf-8") as f:
    dataset = json.load(f)

Path("results").mkdir(exist_ok=True)

# Resume experiments if interrupted
if RESULTS_PATH.exists():
    with open(RESULTS_PATH, encoding="utf-8") as f:
        results = json.load(f)
else:
    results = []

completed = {
    (row["model"], row["problem_id"])
    for row in results
}

start = time.perf_counter()


for size, model in MODELS.items():

    print("\n" + "=" * 60)
    print("MODEL:", model)
    print("=" * 60)

    for i, problem in enumerate(dataset, 1):

        if (model, i) in completed:
            print(f"Problem {i}: already completed")
            continue

        print(
            f"\nProblem {i}/{len(dataset)}",
            flush=True
        )

        problem_start = time.perf_counter()

        expected = problem["label"]

        translation = None
        reasoning = {}
        predicted = "ERROR"
        error = None
        error_stage = None

        translation_time = 0
        reasoning_time = 0

        try:
            # Stage 1: Natural language to FOL
            translation_start = time.perf_counter()

            error_stage = "TRANSLATION"

            translation = translate(
                problem["premises"],
                problem["conclusion"],
                model
            )

            translation_time = (
                time.perf_counter() - translation_start
            )

            if translation["status"] != "SUCCESS":

                predicted = "FORMAT_ERROR"

                error = translation.get("error")

            else:
                premises_fol = translation["premises"]
                conclusion_fol = translation["conclusion"]

                # Basic structural checks
                if (
                    not isinstance(premises_fol, list)
                    or not all(
                        isinstance(p, str) and p.strip()
                        for p in premises_fol
                    )
                    or not isinstance(conclusion_fol, str)
                    or not conclusion_fol.strip()
                ):
                    raise ValueError(
                        "Invalid translation structure"
                    )

                print("Generated premises:")

                for premise in premises_fol:
                    print(" ", premise)

                print(
                    "Generated conclusion:",
                    conclusion_fol
                )

                # Stage 2: Symbolic reasoning
                error_stage = "SYMBOLIC_REASONING"

                reasoning_start = time.perf_counter()

                reasoning = classify(
                    premises_fol,
                    conclusion_fol,
                    timeout=10
                )

                reasoning_time = (
                    time.perf_counter()
                    - reasoning_start
                )

                predicted = reasoning["label"]

                if predicted in VALID_LABELS:

                    if predicted == expected:
                        error_stage = None
                    else:
                        error_stage = "LABEL_MISMATCH"

                else:
                    error = predicted

        except Exception as e:
            predicted = "ERROR"
            error = str(e)

        elapsed = time.perf_counter() - problem_start

        correct = predicted == expected

        results.append({
            "problem_id": i,
            "configuration": "LLM + Prover9/Mace4",
            "model": model,
            "expected": expected,
            "predicted": predicted,
            "correct": correct,

            "natural_language_premises":
                problem["premises"],

            "natural_language_conclusion":
                problem["conclusion"],

            "gold_premises":
                problem["premises-FOL"],

            "gold_conclusion":
                problem["conclusion-FOL"],

            "generated_premises":
                translation.get("premises")
                if translation else None,

            "generated_conclusion":
                translation.get("conclusion")
                if translation else None,

            "raw_output":
                translation.get("raw_output")
                if translation else None,

            "translation_status":
                translation.get("status")
                if translation else "ERROR",

            "positive_proof":
                reasoning.get("positive_proof"),

            "negative_proof":
                reasoning.get("negative_proof"),

            "positive_model":
                reasoning.get("positive_model"),

            "negative_model":
                reasoning.get("negative_model"),

            "translation_time":
                round(translation_time, 2),

            "reasoning_time":
                round(reasoning_time, 2),

            "time_seconds":
                round(elapsed, 2),

            "error_stage": error_stage,
            "error": error
        })

        print("Expected:", expected)
        print("Predicted:", predicted)
        print("Correct:", correct)
        print("Error stage:", error_stage)
        print("Time:", round(elapsed, 2), "seconds")

        # Save after each experiment
        with open(
            RESULTS_PATH,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                results,
                f,
                indent=4,
                ensure_ascii=False
            )

        completed.add((model, i))


# Final evaluation
df = pd.DataFrame(results)

df.to_csv(
    "results/neuro_symbolic_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("NEURO-SYMBOLIC BENCHMARK RESULTS")
print("=" * 60)

for model in df["model"].unique():

    subset = df[df["model"] == model]

    accuracy = subset["correct"].mean() * 100

    coverage = subset["predicted"].isin(
        VALID_LABELS
    ).mean() * 100

    print("\nModel:", model)

    print("Total problems:", len(subset))

    print(
        "Correct predictions:",
        subset["correct"].sum()
    )

    print("Accuracy:", round(accuracy, 2), "%")
    print("Coverage:", round(coverage, 2), "%")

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

    print("\nError stages:")
    print(
        subset.loc[
            ~subset["correct"],
            "error_stage"
        ].value_counts()
    )

    print("\nIncorrect predictions:")
    print(
        subset.loc[
            ~subset["correct"],
            [
                "problem_id",
                "expected",
                "predicted",
                "error_stage"
            ]
        ].to_string(index=False)
    )

print(
    "\nSession execution time:",
    round(time.perf_counter() - start, 2),
    "seconds"
)
