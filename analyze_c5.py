"""Compare C5 with C3 and the other configurations.

Existing files in results/analysis/ are not modified.
All outputs are written to results/analysis_c5/.
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from pathlib import Path


RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "analysis_c5"
ANNOTATION_PATH = OUTPUT_DIR / "semantic_annotation.csv"

LABELS = ["True", "False", "Unknown"]
CONFIG_ORDER = ["C1", "C2", "C3", "C5", "C4"]
KEY = ["model", "problem_id"]

OUTCOMES = [
    "ADOPTED",
    "UNCHANGED",
    "REJECTED_FORMAT",
    "REJECTED_SYNTAX",
    "REJECTED_SOLVER",
    "REJECTED_TIMEOUT"
]

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14
})


def read_json(filename):

    with open(RESULTS_DIR / filename, encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


def save_figure(fig, filename):

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def percent(count, total):

    return round(count / total * 100, 2) if total else None


# ==========================================
# LOAD RESULTS
# ==========================================

def load_all(partial):

    c5 = read_json("semantic_results.json")

    if c5.duplicated(KEY).any():
        raise SystemExit("Duplicate C5 records")

    if len(c5) != 60 and not partial:
        raise SystemExit(
            f"C5 is incomplete: {len(c5)} / 60 records.\n"
            "Finish python run_semantic.py, or use --partial "
            "to compare the completed problems only."
        )

    gold = read_json("gold_results.json").drop(
        columns="model", errors="ignore"
    )

    # C4 has no LLM: repeat it for each model.
    sources = {
        "C1": read_json("baseline_results.json"),
        "C2": read_json("neuro_symbolic_results.json"),
        "C3": read_json("corrected_results.json"),
        "C5": c5,
        "C4": pd.concat(
            [gold.assign(model=m) for m in c5["model"].unique()]
        )
    }

    # Every configuration uses the same problems as C5.
    frames = []

    for configuration, df in sources.items():

        df = c5[KEY].merge(
            df[KEY + ["expected", "predicted"]],
            on=KEY,
            validate="one_to_one"
        )

        if len(df) != len(c5):
            raise SystemExit(
                f"Missing {configuration} records"
            )

        reference = c5.set_index(KEY)["expected"]

        if not df.set_index(KEY)["expected"].equals(reference):
            raise SystemExit(
                f"Label mismatch in {configuration}"
            )

        frames.append(df.assign(configuration=configuration))

    results = pd.concat(frames, ignore_index=True)

    results["correct"] = (
        results["expected"] == results["predicted"]
    )

    results["covered"] = results["predicted"].isin(LABELS)

    return c5, results


# ==========================================
# METRICS
# ==========================================

def summarize(results):

    summary = (
        results
        .groupby(["configuration", "model"])
        .agg(
            total=("correct", "size"),
            correct=("correct", "sum"),
            covered=("covered", "sum")
        )
        .reset_index()
    )

    summary["accuracy"] = (
        summary["correct"] / summary["total"] * 100
    )

    summary["coverage"] = (
        summary["covered"] / summary["total"] * 100
    )

    summary["conditional_accuracy"] = (
        summary["correct"]
        / summary["covered"].replace(0, float("nan"))
        * 100
    )

    summary["configuration"] = pd.Categorical(
        summary["configuration"], CONFIG_ORDER, ordered=True
    )

    return summary.sort_values(
        ["configuration", "model"]
    ).round(2)


def correction_effectiveness(c5):
    """Automatic metrics, separated by C3 solver status.

    Revisions of formulas that C3 could not execute may
    succeed by repairing syntax, not meaning. They must
    not be counted as purely semantic repairs.
    """

    rows = []

    for model, group in c5.groupby("model"):

        subsets = {
            "all": group,
            "c3_executable": group[group["c3_executable"]],
            "c3_not_executable": group[~group["c3_executable"]]
        }

        for name, subset in subsets.items():

            attempts = subset["semantic_correction_attempted"]
            outcomes = subset["revision_outcome"]

            rows.append({
                "model": model,
                "subset": name,
                "problems": len(subset),
                "checked": subset["semantic_status"].isin(
                    ["CONSISTENT", "INCONSISTENT"]
                ).sum(),
                "flagged": (
                    subset["semantic_status"] == "INCONSISTENT"
                ).sum(),
                "sentence_errors":
                    subset["semantic_errors_detected"].sum(),
                "judge_errors": subset["judge_errors"].sum(),
                "correction_attempts": attempts.sum(),
                **{
                    outcome.lower(): (outcomes == outcome).sum()
                    for outcome in OUTCOMES
                },
                "label_improved": subset["improved"].sum(),
                "label_degraded": subset["degraded"].sum()
            })

    return pd.DataFrame(rows)


# ==========================================
# MANUAL ANNOTATION
# ==========================================

def create_annotation_file(c5):
    """Create the file once. Never overwrite annotations.

    The validator verdict is hidden to avoid bias.
    """

    def numbered(items):
        return "\n".join(
            f"{i}. {item}" for i, item in enumerate(items, 1)
        )

    rows = []

    for row in c5.to_dict("records"):

        if row["semantic_status"] == "NOT_ELIGIBLE":
            continue

        adopted = row["revision_outcome"] == "ADOPTED"

        rows.append({
            "model": row["model"],
            "problem_id": row["problem_id"],
            "c3_correct": "",
            "c5_correct": "" if adopted else "same as C3",
            "notes": "",
            "original_text": numbered(
                row["natural_language_premises"]
            ) + "\nC: " + row["natural_language_conclusion"],
            "gold_fol": numbered(row["gold_premises"] or [])
                + "\nC: " + str(row["gold_conclusion"]),
            "c3_fol": numbered(row["c3_premises"])
                + "\nC: " + row["c3_conclusion"],
            "c5_fol": (
                numbered(row["final_premises"])
                + "\nC: " + row["final_conclusion"]
            ) if adopted else ""
        })

    pd.DataFrame(rows).to_csv(
        ANNOTATION_PATH, index=False, encoding="utf-8-sig"
    )


def read_annotations():

    # sep=None also accepts files saved by Excel with ";"
    df = pd.read_csv(
        ANNOTATION_PATH,
        sep=None,
        engine="python",
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False
    )

    df["problem_id"] = df["problem_id"].astype(int)

    for column in ["c3_correct", "c5_correct"]:

        df[column] = df[column].str.strip().str.lower()

        unknown = set(df[column]) - {
            "yes", "no", "", "same as c3"
        }

        if unknown:
            raise SystemExit(
                f"{column}: use yes or no, found {unknown}"
            )

    return df


def semantic_metrics(c5, annotations):
    """Problem-level semantic metrics from human judgement."""

    df = c5.merge(
        annotations[KEY + ["c3_correct", "c5_correct"]],
        on=KEY,
        validate="one_to_one"
    )

    same = df["c5_correct"] == "same as c3"
    df.loc[same, "c5_correct"] = df.loc[same, "c3_correct"]

    complete = (
        df["c3_correct"].isin(["yes", "no"])
        & df["c5_correct"].isin(["yes", "no"])
    )

    if not complete.all():
        print(
            f"\nManual annotation: {complete.sum()} / {len(df)} "
            "problems completed. Semantic metrics are computed "
            "once the file is complete:", ANNOTATION_PATH
        )
        return None

    rows = []

    for model, group in df.groupby("model"):

        total = (c5["model"] == model).sum()

        before = group["c3_correct"] == "yes"
        after = group["c5_correct"] == "yes"
        flagged = group["semantic_status"] == "INCONSISTENT"
        checked = flagged | (
            group["semantic_status"] == "CONSISTENT"
        )

        detected = (flagged & ~before).sum()
        false_alerts = (flagged & before).sum()
        missed = (checked & ~flagged & ~before).sum()

        rows.append({
            "model": model,
            "annotated": len(group),
            "c3_semantically_correct": before.sum(),
            "c5_semantically_correct": after.sum(),
            "c3_semantic_correctness_%":
                percent(before.sum(), total),
            "c5_semantic_correctness_%":
                percent(after.sum(), total),
            "true_detections": detected,
            "false_alerts": false_alerts,
            "missed_errors": missed,
            "detection_precision_%":
                percent(detected, detected + false_alerts),
            "detection_recall_%":
                percent(detected, detected + missed),
            "successful_repairs": (~before & after).sum(),
            "incorrect_modifications": (before & ~after).sum(),
            "right_label_wrong_translation":
                (group["correct"] & ~after).sum()
        })

    return pd.DataFrame(rows)


# ==========================================
# FIGURES
# ==========================================

def plot_metric(summary, metric, title, filename):

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=summary,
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
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)

    ax.legend(title="Model")
    save_figure(fig, filename)


def plot_confusions(results):

    for model, model_results in results.groupby("model"):

        pair = model_results[
            model_results["configuration"].isin(["C3", "C5"])
        ]

        columns = LABELS + sorted(
            set(pair["predicted"]) - set(LABELS)
        )

        fig, axes = plt.subplots(
            2, 1, figsize=(11, 8), sharex=True
        )

        for ax, configuration in zip(axes, ["C3", "C5"]):

            group = pair[pair["configuration"] == configuration]

            confusion = pd.crosstab(
                group["expected"], group["predicted"]
            ).reindex(
                index=LABELS, columns=columns, fill_value=0
            )

            name = (
                f"confusion_{configuration}_"
                + model.replace(":", "_")
            )

            confusion.to_csv(OUTPUT_DIR / f"{name}.csv")

            sns.heatmap(
                confusion,
                annot=True,
                fmt="d",
                cmap="Blues",
                vmin=0,
                vmax=10,
                ax=ax
            )

            ax.set_title(f"{configuration} - {model}")
            ax.set_xlabel("")
            ax.set_ylabel("Expected label")

        axes[-1].set_xlabel("Predicted label")
        axes[-1].tick_params(axis="x", rotation=35)

        save_figure(
            fig,
            f"confusion_C3_vs_C5_{model.replace(':', '_')}.png"
        )


def plot_table(data, title, filename):

    fig, ax = plt.subplots(figsize=(11, 5))
    data.T.plot(kind="barh", ax=ax)

    for bars in ax.containers:
        ax.bar_label(bars, padding=3, fontsize=9)

    ax.invert_yaxis()
    ax.margins(x=0.1)
    ax.set_title(title)
    ax.set_xlabel("Number of problems")
    ax.set_ylabel("")
    ax.legend(title="Model")
    save_figure(fig, filename)


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    c5, results = load_all(args.partial)

    summary = summarize(results)
    summary.to_csv(
        OUTPUT_DIR / "summary_metrics.csv", index=False
    )

    print("\nSUMMARY")
    print(summary.to_string(index=False))

    plot_metric(
        summary, "accuracy",
        "Accuracy Across Configurations",
        "01_accuracy.png"
    )
    plot_metric(
        summary, "coverage",
        "Coverage Across Configurations",
        "02_coverage.png"
    )
    plot_metric(
        summary, "conditional_accuracy",
        "Accuracy Among Classified Problems",
        "03_conditional_accuracy.png"
    )

    plot_confusions(results)

    effectiveness = correction_effectiveness(c5)
    effectiveness.to_csv(
        OUTPUT_DIR / "correction_effectiveness.csv",
        index=False
    )

    print("\nCORRECTION EFFECTIVENESS")
    print(effectiveness.T.to_string(header=False))

    funnel = effectiveness[
        effectiveness["subset"] == "all"
    ].set_index("model")[[
        "problems", "checked", "flagged", "adopted",
        "label_improved", "label_degraded"
    ]]

    plot_table(
        funnel,
        "C5: From Semantic Checks to Changed Labels",
        "04_semantic_correction.png"
    )

    changes = c5[
        c5["predicted"] != c5["c3_prediction"]
    ][[
        "model", "problem_id", "expected", "c3_prediction",
        "predicted", "c3_executable", "improved", "degraded"
    ]]

    changes.to_csv(
        OUTPUT_DIR / "C3_vs_C5_changes.csv", index=False
    )

    print("\nCHANGED PREDICTIONS")
    print(
        changes.to_string(index=False)
        if len(changes) else "None"
    )

    # An annotation file made from partial results would
    # miss problems, so it is only created at the end.
    if len(c5) != 60:
        print("\nPartial results: annotation file not created.")
        return

    if not ANNOTATION_PATH.exists():
        create_annotation_file(c5)
        print("\nAnnotation file created:", ANNOTATION_PATH)

    metrics = semantic_metrics(c5, read_annotations())

    if metrics is not None:

        metrics.to_csv(
            OUTPUT_DIR / "semantic_metrics.csv", index=False
        )

        print("\nSEMANTIC METRICS (manual annotation)")
        print(metrics.set_index("model").T.to_string())

        plot_table(
            metrics.set_index("model")[[
                "true_detections", "false_alerts",
                "missed_errors", "successful_repairs",
                "incorrect_modifications"
            ]],
            "C5: Semantic Detection and Repair",
            "05_semantic_detection.png"
        )


if __name__ == "__main__":
    main()
