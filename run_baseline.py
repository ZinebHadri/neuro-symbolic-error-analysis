
import json
import time
import pandas as pd

from pathlib import Path
from src.baseline import predict_direct
from src.llm import MODELS


with open(
    "data/folio_dev_30.json",
    encoding="utf-8"
) as f:
    dataset = json.load(f)

Path("results").mkdir(exist_ok=True)

results = []
start = time.perf_counter()

for size, model in MODELS.items():

    print("\n" + "=" * 50)
    print("MODEL:", model)
    print("=" * 50)

    for i, problem in enumerate(dataset, 1):

        problem_start = time.perf_counter()

        expected = problem["label"]
        error = None
        raw_output = None

        try:
            result = predict_direct(
                problem["premises"],
                problem["conclusion"],
                model
            )

            predicted = result["label"]
            raw_output = result["raw_output"]

        except Exception as e:
            predicted = "ERROR"
            error = str(e)

        elapsed = time.perf_counter() - problem_start

        correct = predicted == expected

        results.append({
            "problem_id": i,
            "configuration": "LLM only",
            "model": model,
            "expected": expected,
            "predicted": predicted,
            "correct": correct,
            "raw_output": raw_output,
            "time_seconds": round(elapsed, 2),
            "error": error
        })

        print(
            f"Problem {i}/{len(dataset)} | "
            f"Expected: {expected} | "
            f"Predicted: {predicted} | "
            f"Correct: {correct} | "
            f"Time: {elapsed:.2f}s",
            flush=True
        )

        # Save intermediate results
        with open(
            "results/baseline_results.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                results,
                f,
                indent=4,
                ensure_ascii=False
            )

df = pd.DataFrame(results)

df.to_csv(
    "results/baseline_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 50)
print("LLM BASELINE RESULTS")
print("=" * 50)

for model in df["model"].unique():

    subset = df[df["model"] == model]

    accuracy = subset["correct"].mean() * 100

    coverage = subset["predicted"].isin(
        ["True", "False", "Unknown"]
    ).mean() * 100

    print("\nModel:", model)
    print("Total problems:", len(subset))
    print("Correct predictions:", subset["correct"].sum())
    print("Accuracy:", round(accuracy, 2), "%")
    print("Coverage:", round(coverage, 2), "%")

    print("\nAccuracy per class:")
    print(
        subset.groupby("expected")["correct"].mean() * 100
    )

    print("\nConfusion matrix:")
    print(
        pd.crosstab(
            subset["expected"],
            subset["predicted"]
        )
    )

print(
    "\nTotal time:",
    round(time.perf_counter() - start, 2),
    "seconds"
)
