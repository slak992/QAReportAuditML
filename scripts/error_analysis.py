
import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay




BASELINE_ROOT = Path("results/baseline")
OUTPUT_ROOT = Path("results/error_analysis")
TABLES = OUTPUT_ROOT / "tables"
FIGURES = OUTPUT_ROOT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


EXPERIMENTS = [
    "A_report_only",
    "B_primary_numerical",
    "C_primary_textual",
    "D_primary_hybrid"
]


# POPULATIONS = [
#
#     "P1_full",
#
#     "P2_higher_confidence"
# ]


CLASSES = [

    "SUPPORTED",

    "INCORRECT",

    "SUSPICIOUS",

    "INSUFFICIENT_EVIDENCE"
]


TARGET = "final_adjudicated_label"



#Load data
def load_metadata():

    df = pd.read_csv(

        "data/processed/v4_candidate/master_dataset.csv",

        low_memory=False
    )

    assert df["report_id"].is_unique

    df = df.loc[
        df["split"] == "val"
    ].copy()

    assert len(df) == 256

    return df



#Individual experiments
def analyze_experiment(
    experiment,
    population,
    metadata
):

    folder = (

        BASELINE_ROOT

        / experiment

        / population
    )

    comparison = pd.read_csv(

        folder / "model_comparison.csv"
    )

    best = comparison.sort_values(

        ["macro_f1", "weighted_f1", "accuracy"],

        ascending=False

    ).iloc[0].to_dict()

    predictions = pd.read_csv(

        folder / "validation_predictions.csv"
    )

    assert predictions["report_id"].is_unique

    assert set(predictions["report_id"]) == set(
        metadata["report_id"]
    )

    df = predictions.merge(

        metadata,

        on="report_id",

        how="inner",

        validate="one_to_one"
    )

    assert df["actual_label"].eq(
        df[TARGET]
    ).all()

    df["correct_prediction"] = (

        df["actual_label"]

        == df["predicted_label"]
    )

    df["experiment"] = experiment

    df["population"] = population

    report = pd.read_csv(

        folder / "classification_report.csv",

        index_col=0
    )

    per_class = report.loc[

        CLASSES,

        ["precision", "recall", "f1-score", "support"]

    ].reset_index()

    per_class = per_class.rename(

        columns={"index": "class"}
    )

    per_class["experiment"] = experiment

    per_class["population"] = population

    errors = df.loc[
        ~df["correct_prediction"]
    ].copy()

    confusion = pd.read_csv(

        folder / "confusion_matrix.csv",

        index_col=0
    )

    confusion = confusion.reindex(

        index=CLASSES,

        columns=CLASSES
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    display = ConfusionMatrixDisplay(

        confusion_matrix=confusion.to_numpy(),

        display_labels=CLASSES
    )

    display.plot(

        ax=ax,

        cmap="Blues",

        xticks_rotation=35,

        colorbar=False
    )

    ax.set_title(

        f"{experiment}\n{population}"
    )

    fig.tight_layout()

    fig.savefig(

        FIGURES
        / f"{experiment}_{population}_confusion.png",

        dpi=180,

        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n" + "=" * 70)

    print("Experiment:", experiment)

    print("Population:", population)

    print("Correct predictions:", int(
        df["correct_prediction"].sum()
    ))

    print("Incorrect predictions:", len(errors))

    print("\nPer-class performance:")

    print(

        per_class[

            ["class", "precision", "recall", "f1-score"]

        ].round(4).to_string(index=False)
    )

    return best, per_class, df, errors


def analyze_error_patterns(errors):

    patterns = errors.groupby(

        [

            "experiment",

            "population",

            "actual_label",

            "predicted_label"
        ]

    ).size().reset_index(name="error_count")

    patterns = patterns.sort_values(

        "error_count",

        ascending=False
    )

    patterns.to_csv(

        TABLES / "misclassification_patterns.csv",

        index=False
    )

    print("\nMOST FREQUENT ERROR PATTERNS")

    print(

        patterns.head(20).to_string(index=False)
    )

    return patterns




def analyze_prediction_distribution(predictions):

    distribution = predictions.groupby(

        [
            "experiment",
            "population",
            "predicted_label"
        ]

    ).size().reset_index(name="prediction_count")
    distribution.to_csv(

        TABLES / "predicted_class_distribution.csv",

        index=False
    )

    print("\nPREDICTED CLASS DISTRIBUTION")

    print(distribution.to_string(index=False))

    return distribution


def analyze_review_tiers(predictions):
    tier_results = predictions.groupby(
        [
            "experiment",
            "population",
            "review_tier"
        ],

        dropna=False

    )["correct_prediction"].agg(
        total_reports="size",
        correct_predictions="sum",
        accuracy="mean"

    ).reset_index()

    tier_results.to_csv(

        TABLES / "performance_by_review_tier.csv",

        index=False
    )

    return tier_results



def analyze_evidence_characteristics(predictions):

    candidate_columns = [
        "log_event_count",
        "total_assertions",
        "passed_assertions",
        "failed_assertions",
        "unknown_assertions",
        "assertion_pass_rate",
        "terminal_event_count",
        "exception_event_count",
        "max_observed_retry_count",
        "evidence_gap_count"
    ]

    available_columns = [
        column
        for column in candidate_columns
        if column in predictions.columns
    ]

    for column in available_columns:

        predictions[column] = pd.to_numeric(

            predictions[column],

            errors="coerce"
        )

    statistics = predictions.groupby(

        [

            "experiment",
            "population",
            "correct_prediction"
        ]

    )[available_columns].agg(

        ["count", "mean", "median"]
    )

    statistics.to_csv(

        TABLES / "error_evidence_statistics.csv"
    )

    return statistics


#model comparisions charts

def plot_model_comparison(summary):

    pivot = summary.pivot(
        index="experiment",
        columns="population",
        values="macro_f1"
    )

    pivot = pivot.reindex(EXPERIMENTS)

    ax = pivot.plot(

        kind="bar",

        figsize=(11, 6)
    )

    ax.set_title(
        "Validation Macro-F1 by Feature Configuration"
    )

    ax.set_ylabel("Macro-F1")

    ax.set_xlabel("Configuration")

    ax.set_ylim(0, 1)

    ax.tick_params(axis="x", rotation=20)

    ax.legend(

        ["Full corpus", "Higher confidence"]
    )

    for container in ax.containers:

        ax.bar_label(

            container,

            fmt="%.3f",

            padding=3
        )

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(

        FIGURES / "macro_f1_comparison.png",

        dpi=180,

        bbox_inches="tight"
    )

    plt.close(fig)


#Performance per class
def plot_class_performance(per_class):
    subset = per_class.loc[
        per_class["population"] == "P1_full"
        ]
    pivot = subset.pivot(
        index="class",
        columns="experiment",
        values="f1-score"
    )
    pivot = pivot.reindex(CLASSES)
    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6)
    )
    ax.set_title(
        f"Per-Class F1 — P1_full"
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-score")
    ax.tick_params(axis="x", rotation=20)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(
        FIGURES
        / f"per_class_f1_P1_full.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    # for population in POPULATIONS:
    #
    #     subset = per_class.loc[
    #
    #         per_class["population"] == population
    #     ]
    #
    #     pivot = subset.pivot(
    #
    #         index="class",
    #
    #         columns="experiment",
    #
    #         values="f1-score"
    #     )
    #
    #     pivot = pivot.reindex(CLASSES)
    #
    #     ax = pivot.plot(
    #
    #         kind="bar",
    #
    #         figsize=(12, 6)
    #     )
    #
    #     ax.set_title(
    #
    #         f"Per-Class F1 — {population}"
    #     )
    #
    #     ax.set_ylim(0, 1)
    #
    #     ax.set_ylabel("F1-score")
    #
    #     ax.tick_params(axis="x", rotation=20)
    #
    #     fig = ax.get_figure()
    #
    #     fig.tight_layout()
    #
    #     fig.savefig(
    #
    #         FIGURES
    #         / f"per_class_f1_{population}.png",
    #
    #         dpi=180,
    #
    #         bbox_inches="tight"
    #     )
    #
    #     plt.close(fig)


#Compare report only and hybrid
def analyze_evidence_contribution(predictions):

    results = []

    subset = predictions.loc[

        predictions["population"] == "P1_full"
        ]

    baseline = subset.loc[
        subset["experiment"] == "A_report_only",
        ["report_id", "correct_prediction"]
    ].rename(
        columns={
            "correct_prediction": "baseline_correct"
        }
    )

    hybrid = subset.loc[
        subset["experiment"] == "D_primary_hybrid",
        ["report_id", "correct_prediction"]
    ].rename(
        columns={
            "correct_prediction": "hybrid_correct"
        }
    )

    paired = baseline.merge(
        hybrid,
        on="report_id",
        validate="one_to_one"
    )

    paired["population"] = "P1_full"

    conditions = [

        paired["baseline_correct"]
        & paired["hybrid_correct"],

        ~paired["baseline_correct"]
        & paired["hybrid_correct"],

        paired["baseline_correct"]
        & ~paired["hybrid_correct"],

        ~paired["baseline_correct"]
        & ~paired["hybrid_correct"]
    ]

    categories = [
        "both_correct",
        "hybrid_corrected_baseline_error",
        "hybrid_introduced_error",
        "both_incorrect"
    ]

    paired["outcome"] = np.select(
        conditions,
        categories,
        default="unknown"
    )

    results.append(paired)

    # for population in POPULATIONS:

        # subset = predictions.loc[
        #
        #     predictions["population"] == population
        # ]
        #
        # baseline = subset.loc[
        #
        #     subset["experiment"] == "A_report_only",
        #
        #     ["report_id", "correct_prediction"]
        #
        # ].rename(
        #
        #     columns={
        #         "correct_prediction": "baseline_correct"
        #     }
        # )
        #
        # hybrid = subset.loc[
        #
        #     subset["experiment"] == "D_primary_hybrid",
        #
        #     ["report_id", "correct_prediction"]
        #
        # ].rename(
        #
        #     columns={
        #         "correct_prediction": "hybrid_correct"
        #     }
        # )
        #
        # paired = baseline.merge(
        #
        #     hybrid,
        #
        #     on="report_id",
        #
        #     validate="one_to_one"
        # )
        #
        # paired["population"] = population
        #
        # conditions = [
        #
        #     paired["baseline_correct"]
        #     & paired["hybrid_correct"],
        #
        #     ~paired["baseline_correct"]
        #     & paired["hybrid_correct"],
        #
        #     paired["baseline_correct"]
        #     & ~paired["hybrid_correct"],
        #
        #     ~paired["baseline_correct"]
        #     & ~paired["hybrid_correct"]
        # ]
        #
        # categories = [
        #
        #     "both_correct",
        #
        #     "hybrid_corrected_baseline_error",
        #
        #     "hybrid_introduced_error",
        #
        #     "both_incorrect"
        # ]
        #
        # paired["outcome"] = np.select(
        #
        #     conditions,
        #
        #     categories,
        #
        #     default="unknown"
        # )
        #
        # results.append(paired)

    result = pd.concat(
        results,
        ignore_index=True
    )
    result.to_csv(
        TABLES / "paired_evidence_contribution.csv",
        index=False
    )

    counts = pd.crosstab(
        result["population"],
        result["outcome"]
    )

    counts.to_csv(
        TABLES / "paired_evidence_contribution_summary.csv"
    )

    print("\nPAIRED REPORT-ONLY VS HYBRID COMPARISON")

    print(counts.to_string())

    return counts


#Misclassified reports details

def save_error_details(errors):

    selected_columns = [

        "experiment",
        "population",
        "report_id",
        "test_case_id",
        "actual_label",
        "predicted_label",
        "review_tier",
        "reported_status",
        "test_description",
        "expected_result",
        "reported_summary",
        "reported_error_message",
        "primary_execution_evidence_text",
        "related_execution_evidence_text",
        "total_assertions",
        "failed_assertions",
        "terminal_event_count",
        "exception_event_count"
    ]

    selected_columns = [

        column

        for column in selected_columns

        if column in errors.columns
    ]

    errors[selected_columns].to_csv(

        TABLES / "misclassified_reports.csv",

        index=False
    )

def error_analysis():

    metadata = load_metadata()
    best_models = []
    class_results = []
    all_predictions = []
    all_errors = []

    for experiment in EXPERIMENTS:
        best, per_class, predictions, errors = (
            analyze_experiment(
                experiment,
                "P1_full",
                metadata
            )
        )
        best_models.append(best)
        class_results.append(per_class)
        all_predictions.append(predictions)
        all_errors.append(errors)

        # for population in POPULATIONS:

            # best, per_class, predictions, errors = (
            #
            #     analyze_experiment(
            #
            #         experiment,
            #
            #         population,
            #
            #         metadata
            #     )
            # )
            #
            # best_models.append(best)
            #
            # class_results.append(per_class)
            #
            # all_predictions.append(predictions)
            #
            # all_errors.append(errors)

    summary = pd.DataFrame(best_models)
    summary = summary.sort_values(

        "macro_f1",

        ascending=False
    )

    per_class = pd.concat(

        class_results,

        ignore_index=True
    )

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )
    errors = pd.concat(
        all_errors,
        ignore_index=True
    )
    summary.to_csv(
        TABLES / "overall_best_models.csv",
        index=False
    )

    per_class.to_csv(
        TABLES / "per_class_metrics.csv",
        index=False
    )

    analyze_error_patterns(errors)
    analyze_prediction_distribution(predictions)
    analyze_review_tiers(predictions)
    analyze_evidence_characteristics(predictions)
    paired_results = analyze_evidence_contribution(
        predictions
    )
    save_error_details(errors)
    plot_model_comparison(summary)
    plot_class_performance(per_class)
    final_summary = {

        "experimental_configurations": 4,

        "training_populations": 2,

        "models_analyzed": len(best_models),

        "validation_reports_per_model": len(metadata),

        "total_prediction_instances": len(predictions),

        "total_error_instances": len(errors),

        "best_model": summary.iloc[0].to_dict(),

        "test_evaluated": False,

        "real_holdout_evaluated": False,

        "training_approved": False
    }
    with (
        OUTPUT_ROOT / "error_analysis_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            final_summary,
            file,
            indent=2,
            default=str
        )

    print("\nOVERALL BEST MODELS")

    print(

        summary[[
            "experiment",
            "population",
            "model",
            "representation",
            "accuracy",
            "macro_f1",
            "weighted_f1"

        ]].round(4).to_string(index=False)
    )

    print("\nOUTPUT DIRECTORY:", OUTPUT_ROOT)

    print("\nERROR ANALYSIS COMPLETED")


if __name__ == "__main__":

    error_analysis()
