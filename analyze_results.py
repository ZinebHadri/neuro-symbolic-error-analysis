
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path



RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["True", "False", "Unknown"]

MODEL_ORDER = [
    "qwen2.5:3b",
    "qwen2.5:7b"
]

CONFIG_ORDER = [
    "C1",
    "C2",
    "C2-Controlled",
    "C3",
    "C4"
]

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14
})


# ==========================================
# LOAD RESULTS
# ==========================================

def load_results(filename, configuration):

    path = RESULTS_DIR / filename

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    df["configuration"] = configuration

    if configuration == "C4":
        df["model"] = "Gold FOL"

    df["correct"] = (
        df["expected"] == df["predicted"]
    )

    df["covered"] = df["predicted"].isin(
        LABELS
    )

    return df


baseline = load_results(
    "baseline_results.json", "C1"
)

neuro = load_results(
    "neuro_symbolic_results.json", "C2"
)

controlled = load_results(
    "controlled_results.json",
    "C2-Controlled"
)

corrected = load_results(
    "corrected_results.json", "C3"
)

gold = load_results(
    "gold_results.json", "C4"
)


all_results = pd.concat(
    [
        baseline,
        neuro,
        controlled,
        corrected,
        gold
    ],
    ignore_index=True
)


# ==========================================
# CHECK EXPERIMENT COMPLETENESS
# ==========================================

counts = all_results.groupby(
    ["configuration", "model"]
).size()

if len(all_results) != 270:
    raise ValueError(
        f"Expected 270 evaluations, "
        f"found {len(all_results)}"
    )

if len(counts) != 9 or not counts.eq(30).all():
    raise ValueError(
        "Incomplete experimental groups"
    )

if all_results.duplicated(
    ["configuration", "model", "problem_id"]
).any():
    raise ValueError(
        "Duplicate experimental records"
    )

# Ensure every configuration uses
# the same reference labels and problem IDs.

reference = gold.set_index(
    "problem_id"
)["expected"].sort_index()

for _, group in all_results.groupby(
    ["configuration", "model"]
):

    current = group.set_index(
        "problem_id"
    )["expected"].sort_index()

    if not current.equals(reference):
        raise ValueError(
            "Dataset alignment error"
        )


all_results.to_csv(
    OUTPUT_DIR / "all_experiments.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# SUMMARY TABLE
# ==========================================

summary = (
    all_results
    .groupby(["configuration", "model"])
    .agg(
        total=("correct", "size"),
        correct=("correct", "sum"),
        covered=("covered", "sum")
    )
    .reset_index()
)

summary["accuracy"] = (
    summary["correct"]
    / summary["total"] * 100
)

summary["coverage"] = (
    summary["covered"]
    / summary["total"] * 100
)

summary["conditional_accuracy"] = (
    summary["correct"]
    / summary["covered"].replace(0, float("nan"))
    * 100
)

summary = summary.round(2)

summary.to_csv(
    OUTPUT_DIR / "summary_metrics.csv",
    index=False
)

print("\nEXPERIMENTAL SUMMARY")
print(summary.to_string(index=False))




def plot_metric(metric, title, filename):

    data = summary.copy()

    data["configuration"] = pd.Categorical(
        data["configuration"],
        categories=CONFIG_ORDER,
        ordered=True
    )

    data = data.sort_values("configuration")

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=data,
        x="configuration",
        y=metric,
        hue="model",
        errorbar=None,
        ax=ax
    )

    ax.set_ylim(0, 115)
    ax.set_title(title)
    ax.set_xlabel("Experimental configuration")
    ax.set_ylabel(metric.replace("_", " ").title() + " (%)")

    for bars in ax.containers:

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3,
            fontsize=9
        )

    ax.legend(title="Model")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        bbox_inches="tight"
    )

    plt.close(fig)


plot_metric(
    "accuracy",
    "Accuracy Across Experimental Configurations",
    "01_accuracy_comparison.png"
)




plot_metric(
    "coverage",
    "Classification Coverage",
    "02_coverage_comparison.png"
)



plot_metric(
    "conditional_accuracy",
    "Accuracy Among Successfully Classified Problems",
    "03_conditional_accuracy.png"
)


# ==========================================
# FIGURE 4: ACCURACY PER CLASS
# ==========================================

class_accuracy = (
    all_results
    .groupby(
        ["configuration", "model", "expected"]
    )["correct"]
    .mean()
    .mul(100)
    .reset_index(name="accuracy")
)

class_accuracy.to_csv(
    OUTPUT_DIR / "accuracy_per_class.csv",
    index=False
)

class_accuracy["experiment"] = (
    class_accuracy["configuration"]
    + " / "
    + class_accuracy["model"]
)

matrix = class_accuracy.pivot(
    index="experiment",
    columns="expected",
    values="accuracy"
)

matrix = matrix.reindex(columns=LABELS)

fig, ax = plt.subplots(figsize=(9, 7))

sns.heatmap(
    matrix,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    ax=ax
)

ax.set_title("Accuracy by Logical Class (%)")
ax.set_xlabel("Expected class")
ax.set_ylabel("Configuration and model")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "04_accuracy_per_class.png",
    bbox_inches="tight"
)

plt.close(fig)




for (configuration, model), group in (
    all_results.groupby(
        ["configuration", "model"]
    )
):

    predicted_labels = LABELS + sorted(
        set(group["predicted"]) - set(LABELS)
    )

    confusion = pd.crosstab(
        group["expected"],
        group["predicted"]
    ).reindex(
        index=LABELS,
        columns=predicted_labels,
        fill_value=0
    )

    model_name = model.replace(":", "_")
    model_name = model_name.replace(" ", "_")

    filename = (
        f"confusion_{configuration}_{model_name}"
    )

    confusion.to_csv(
        OUTPUT_DIR / f"{filename}.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        vmin=0,
        vmax=10,
        ax=ax
    )

    ax.set_title(
        f"Confusion Matrix - {configuration} - {model}"
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Expected label")

    plt.xticks(rotation=35, ha="right")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# FIGURE 6: OUTCOME DISTRIBUTION
# ==========================================

def outcome_category(row):

    if row["correct"]:
        return "Correct"

    if row["covered"]:
        return "Incorrect classification"

    return row["predicted"]


all_results["outcome"] = all_results.apply(
    outcome_category,
    axis=1
)

all_results["experiment"] = (
    all_results["configuration"]
    + " / "
    + all_results["model"]
)

distribution = pd.crosstab(
    all_results["experiment"],
    all_results["outcome"]
)

distribution.to_csv(
    OUTPUT_DIR / "outcome_distribution.csv"
)

ax = distribution.plot(
    kind="bar",
    stacked=True,
    figsize=(13, 7),
    colormap="tab20"
)

ax.set_title("Distribution of Experimental Outcomes")
ax.set_xlabel("Experiment")
ax.set_ylabel("Number of problems")

plt.xticks(rotation=35, ha="right")

plt.legend(
    title="Outcome",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_outcome_distribution.png",
    bbox_inches="tight"
)

plt.close()


# ==========================================
# FIGURE 7: CORRECTION EFFECTIVENESS
# ==========================================

correction_summary = []

for model, group in corrected.groupby("model"):

    attempts = group[
        group["correction_attempted"] == True
    ]

    successful = attempts["improved"].sum()

    correction_summary.append({

        "model": model,

        "normalization_applied":
            group["normalization_applied"].sum(),

        "correction_attempts":
            len(attempts),

        "improved_without_llm_correction":
            group.loc[
                ~group["correction_attempted"],
                "improved"
            ].sum(),

        "improved_after_llm_correction":
            successful,

        "degraded_predictions":
            group["degraded"].sum(),

        "correction_recovery_rate":
            round(
                successful / len(attempts) * 100,
                2
            ) if len(attempts) else 0
    })


correction_df = pd.DataFrame(
    correction_summary
)

correction_df.to_csv(
    OUTPUT_DIR / "correction_effectiveness.csv",
    index=False
)

correction_plot = correction_df.set_index(
    "model"
)[[
    "improved_without_llm_correction",
    "improved_after_llm_correction",
    "degraded_predictions"
]]

ax = correction_plot.plot(
    kind="bar",
    figsize=(9, 5)
)

ax.set_title("Effect of Normalization and LLM Correction")
ax.set_ylabel("Number of problems")
ax.set_xlabel("Model")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_correction_effectiveness.png",
    bbox_inches="tight"
)

plt.close()


# ==========================================
# FIGURE 8: EXECUTION TIME
# ==========================================

timing = all_results.copy()

timing["measured_time"] = timing["time_seconds"]

controlled_mask = (
    timing["configuration"] == "C2-Controlled"
)

timing.loc[
    controlled_mask, "measured_time"
] = timing.loc[
    controlled_mask, "reasoning_time"
]

timing_summary = (
    timing.groupby(
        ["configuration", "model"]
    )["measured_time"]
    .agg(["sum", "mean", "median"])
    .reset_index()
)

timing_summary.to_csv(
    OUTPUT_DIR / "execution_times.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=timing_summary,
    x="configuration",
    y="mean",
    hue="model",
    errorbar=None,
    ax=ax
)

ax.set_title(
    "Measured Processing Time per Problem"
)

ax.set_xlabel("Experimental configuration")
ax.set_ylabel("Mean time (seconds)")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "08_execution_time.png",
    bbox_inches="tight"
)

plt.close(fig)




def compare_predictions(
    first, second, comparison_name
):

    paired = first[[
        "problem_id",
        "model",
        "expected",
        "predicted",
        "correct"
    ]].merge(
        second[[
            "problem_id",
            "model",
            "expected",
            "predicted",
            "correct"
        ]],
        on=["problem_id", "model"],
        suffixes=("_before", "_after"),
        validate="one_to_one"
    )

    if len(paired) != len(first) or len(paired) != len(second):
        raise ValueError("Incomplete paired comparison")

    if not (
        paired["expected_before"]
        == paired["expected_after"]
    ).all():
        raise ValueError("Reference label mismatch")

    paired["improved"] = (
        ~paired["correct_before"]
        & paired["correct_after"]
    )

    paired["degraded"] = (
        paired["correct_before"]
        & ~paired["correct_after"]
    )

    paired["prediction_changed"] = (
        paired["predicted_before"]
        != paired["predicted_after"]
    )

    paired.to_csv(
        OUTPUT_DIR / f"{comparison_name}.csv",
        index=False
    )

    print(f"\n{comparison_name}")

    print(
        paired.groupby("model")[[
            "improved",
            "degraded",
            "prediction_changed"
        ]].sum()
    )


compare_predictions(
    neuro,
    controlled,
    "C2_vs_C2_controlled"
)

compare_predictions(
    controlled,
    corrected,
    "C2_controlled_vs_C3"
)

compare_predictions(
    baseline,
    corrected,
    "C1_vs_C3"
)




solver_columns = [
    "positive_proof",
    "negative_proof",
    "positive_model",
    "negative_model"
]

diagnostics = []

for configuration, data in [
    ("C2", neuro),
    ("C2-Controlled", controlled),
    ("C3", corrected),
    ("C4", gold)
]:

    for model, group in data.groupby("model"):

        for column in solver_columns:

            if column not in group.columns:
                continue

            counts = (
                group[column]
                .fillna("NOT_RUN_OR_MISSING")
                .value_counts()
            )

            for status, count in counts.items():

                diagnostics.append({
                    "configuration": configuration,
                    "model": model,
                    "solver_check": column,
                    "status": status,
                    "count": count
                })


pd.DataFrame(diagnostics).to_csv(
    OUTPUT_DIR / "solver_diagnostics.csv",
    index=False
)




errors = all_results[
    ~all_results["correct"]
].copy()

# Preserve observations without assuming
# the underlying cause of each failure.

errors["manual_error_category"] = ""
errors["secondary_error_category"] = ""
errors["manual_analysis"] = ""
errors["evidence"] = ""

errors.to_csv(
    OUTPUT_DIR / "manual_error_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)




print("\n" + "=" * 60)
print("ANALYSIS COMPLETED")
print("=" * 60)

print(
    "Total experimental records:",
    len(all_results)
)

print(
    "Incorrect experimental records:",
    len(errors)
)

print("\nCORRECTION EFFECTIVENESS")
print(correction_df.to_string(index=False))

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    print("-", path.name)

print("\nOutput directory:", OUTPUT_DIR.resolve())
