
import json
import time
import pandas as pd
from pathlib import Path

from src.fol_converter import convert_problem
from src.reasoner import classify

# Load dataset
with open(
    "data/folio_dev_30.json",
    encoding="utf-8"
) as f:
    dataset = json.load(f)

Path("results").mkdir(exist_ok=True)

results = []
start = time.perf_counter()

for i, problem in enumerate(dataset, 1):

    print(f"\nProblem {i}/{len(dataset)}", flush=True)

    expected = problem["label"]
    problem_start = time.perf_counter()

    details = {}
    converted = None
    error = None

    try:
        converted = convert_problem(problem)

        details = classify(
            converted["premises"],
            converted["conclusion"],
            timeout=10
        )

        predicted = details["label"]

    except Exception as e:
        predicted = "ERROR"
        error = str(e)
        print("Error:", error)

    elapsed = time.perf_counter() - problem_start

    correct = predicted == expected

    results.append({
        "problem_id": i,
        "configuration": "Gold FOL",
        "expected": expected,
        "predicted": predicted,
        "correct": correct,
        "time_seconds": round(elapsed, 2),
        "positive_proof": details.get("positive_proof"),
        "negative_proof": details.get("negative_proof"),
        "positive_model": details.get("positive_model"),
        "negative_model": details.get("negative_model"),
        "original_premises": problem["premises-FOL"],
        "original_conclusion": problem["conclusion-FOL"],
        "converted_fol": converted,
        "error": error
    })

    print("Expected:", expected)
    print("Predicted:", predicted)
    print("Correct:", correct)
    print("Time:", round(elapsed, 2), "seconds")

    # Save intermediate results
    with open(
        "results/gold_results.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

# Create results dataframe
df = pd.DataFrame(results)

df.to_csv(
    "results/gold_results.csv",
    index=False,
    encoding="utf-8-sig"
)

accuracy = df["correct"].mean() * 100

coverage = df["predicted"].isin(
    ["True", "False", "Unknown"]
).mean() * 100

print("\n" + "=" * 50)
print("GOLD FOL BENCHMARK RESULTS")
print("=" * 50)

print("Total problems:", len(df))
print("Correct predictions:", df["correct"].sum())
print("Accuracy:", round(accuracy, 2), "%")
print("Coverage:", round(coverage, 2), "%")

print("\nPrediction distribution:")
print(df["predicted"].value_counts())

print("\nAccuracy per class:")
print(df.groupby("expected")["correct"].mean() * 100)

print("\nConfusion matrix:")
print(pd.crosstab(
    df["expected"],
    df["predicted"],
    rownames=["Expected"],
    colnames=["Predicted"]
))

print("\nIncorrect predictions:")
print(
    df.loc[
        ~df["correct"],
        ["problem_id", "expected", "predicted", "error"]
    ]
)

print("\nTotal time:",
      round(time.perf_counter() - start, 2),
      "seconds")
