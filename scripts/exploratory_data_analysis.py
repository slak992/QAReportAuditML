import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.ingestion.report_loader import load_reports
from src.ingestion.label_loader import load_labels
from src.ingestion.log_loader import load_execution_logs


logger = get_logger(__name__)

TARGET = "final_adjudicated_label"

CLASSES = [
    "SUPPORTED",
    "INCORRECT",
    "SUSPICIOUS",
    "INSUFFICIENT_EVIDENCE"
]

CLASS_COLORS = [
    "#4C956C",
    "#C75C5C",
    "#D9A441",
    "#6485B5"
]

OUTPUT_DIR = Path("results/eda")
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

TEXT_COLUMNS = [
    "test_description",
    "expected_result",
    "reported_summary",
    "reported_error_message"
]


def create_output_directories():
    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

#loading the qa reports logs and labels
def load_datasets():
    config = load_config(
        "configs/data_config.yaml"
    )
    paths = config["paths"]
    reports = load_reports(
        paths["validated_reports"]
    )
    labels = load_labels(
        paths["labels"]
    )
    # evidence = pd.read_csv(
    #     paths["evidence"],
    #     dtype={
    #         "report_id": str,
    #         "execution_id": str,
    #         "test_case_id": str
    #     }
    # )
    evidence = pd.read_csv(
        paths["evidence"], low_memory=False,
        dtype={
            "report_id": str,
            "execution_id": str,
            "test_case_id": str
        }
    )
    logs = load_execution_logs( paths["combined_logs"] )

    #quick data assertions
    assert reports["report_id"].is_unique
    assert evidence["report_id"].is_unique
    assert labels["report_id"].is_unique
    assert set(reports["report_id"]) == set(evidence["report_id"])
    assert set(reports["report_id"]) == set(labels["report_id"])

    # Verify evidence attribution keys
    # identifier_check = reports[
    #     ["report_id", "execution_id"]
    # ].merge(
    #     evidence[
    #         ["report_id", "execution_id"]
    #     ],
    #     on="report_id",
    #     suffixes=("_report", "_evidence"),
    #     validate="one_to_one"
    # )
    identifier_check = reports[
        ["report_id", "execution_id", "test_case_id"]
    ].merge(
        evidence[
            ["report_id", "execution_id", "test_case_id"]
        ],
        on="report_id",
        suffixes=("_report", "_evidence"),
        validate="one_to_one"
    )

    for column in ["execution_id", "test_case_id"]:
        assert (
            identifier_check[f"{column}_report"]
            == identifier_check[f"{column}_evidence"]
        ).all(), f"Identifier mismatch: {column}"

    # Verify labels again
    label_check = reports[
        ["report_id", TARGET]
    ].merge(
        labels[["report_id", "final_label"]],
        on="report_id",
        validate="one_to_one"
    )
    assert (
        label_check[TARGET]
        == label_check["final_label"]
    ).all()
    # Prevent duplicate column names
    evidence_columns = [
        column
        for column in evidence.columns
        if column not in reports.columns
        or column == "report_id"
    ]

    df = reports.merge(
        evidence[evidence_columns],
        on="report_id",
        how="inner",
        validate="one_to_one"
    )
    assert len(df) == len(reports)
    assert df[TARGET].isin(CLASSES).all()

    logger.info(
        "EDA dataset shape: %s",
        df.shape
    )

    return reports, labels, evidence, logs, df

def analyze_dataset_overview(
    reports,
    labels,
    evidence,
    logs,
    df
):
    overview = {
        "total_reports": len(reports),
        "report_columns": len(reports.columns),
        "label_records": len(labels),
        "evidence_rows": len(evidence),
        "evidence_columns": len(evidence.columns),
        "combined_columns": len(df.columns),
        "unique_reports":
            int(df["report_id"].nunique()),
        "unique_report_executions":
            int(df["execution_id"].nunique()),
        "unique_test_cases":
            int(df["test_case_id"].nunique()),
        "total_execution_events":
            len(logs),
        "unique_log_executions":
            len({
                event["execution_id"]
                for event in logs
            }),
        "number_of_classes":
            int(df[TARGET].nunique()),
        "duplicate_report_ids":
            int(df["report_id"].duplicated().sum())
    }

    pd.DataFrame(
        list(overview.items()),
        columns=["metric", "value"]
    ).to_csv(
        TABLE_DIR / "dataset_overview.csv",
        index=False
    )

    column_summary = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "unique_values": df.nunique().values,
        "non_null_count": df.notna().sum().values
    })

    column_summary.to_csv(
        TABLE_DIR / "column_summary.csv",
        index=False
    )

    df.describe(
        include="all"
    ).transpose().to_csv(
        TABLE_DIR / "descriptive_statistics.csv"
    )

    print("\n5.1 Dataset Overview")

    for key, value in overview.items():
        print(f"{key}: {value}")
    return overview




def analyze_class_distribution(df):
    counts = (
        df[TARGET]
        .value_counts()
        .reindex(CLASSES, fill_value=0)
    )
    percentages = (
        counts / len(df) * 100
    )
    distribution = pd.DataFrame({
        "class": counts.index,
        "count": counts.values,
        "percentage": percentages.values
    })

    distribution.to_csv(
        TABLE_DIR / "class_distribution.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        counts.index,
        counts.values,
        color=CLASS_COLORS
    )
    for bar, count in zip(bars, counts.values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha="center",
            va="bottom"
        )
    plt.title("QA Report Reliability Class Distribution")
    plt.ylabel("Number of Reports")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, counts.max() * 1.15)

    save_figure("class_distribution.png")
    positive_counts = counts[counts > 0]

    imbalance_ratio = (
        float(counts.max() / positive_counts.min())
        if len(positive_counts) == len(CLASSES)
        else None
    )
    print("\n5.2 Class Distribution")

    print(distribution.to_string(index=False))

    print("Imbalance ratio:", imbalance_ratio)
    return {
        "class_counts": counts.to_dict(),
        "class_percentages":
            percentages.round(4).to_dict(),
        "imbalance_ratio": imbalance_ratio,

    }

def analyze_missing_values(df):
    blank_counts = {}
    for column in df.columns:
        if (
            pd.api.types.is_object_dtype(df[column])
            or pd.api.types.is_string_dtype(df[column])
        ):
            blank_counts[column] = int(
                df[column]
                .astype("string")
                .str.strip()
                .eq("")
                .sum()
            )
        else:
            blank_counts[column] = 0
    missing = pd.DataFrame({

        "column": df.columns,

        "missing_count":
            df.isna().sum().values,

        "blank_string_count": [
            blank_counts[column]
            for column in df.columns
        ]
    })

    missing["missing_percentage"] = (
        missing["missing_count"]
        / len(df)
        * 100
    )

    missing = missing.sort_values(
        "missing_percentage",
        ascending=False
    )

    missing.to_csv(
        TABLE_DIR / "missing_value_summary.csv",
        index=False
    )

    top_missing = missing[
        missing["missing_count"] > 0
    ].head(25)

    if not top_missing.empty:

        plt.figure(figsize=(11, 10))

        plt.barh(
            top_missing["column"],
            top_missing["missing_percentage"]
        )

        plt.gca().invert_yaxis()
        plt.xlabel("Missing Values (%)")
        plt.title("Top 25 Columns by Missingness")
        save_figure("missing_values.png")

    print("\n5.3 Missing Value Analysis")
    print(
        missing.head(15).to_string(index=False)
    )
    return {
        "columns_with_missing_values": int(
            (missing["missing_count"] > 0).sum()
        ),
        "total_missing_cells":
            int(missing["missing_count"].sum()),
        "columns_above_50_percent_missing":
            missing.loc[
                missing["missing_percentage"] > 50,
                "column"
            ].tolist()
    }

def tokenize_text(text):

    return re.findall(
        r"\b\w+\b",
        str(text).lower()
    )


def analyze_report_text(df):
    text_columns = [
        column
        for column in TEXT_COLUMNS
        if column in df.columns
    ]
    text_df = df[
        ["report_id", TARGET]
    ].copy()
    field_statistics = []
    for column in text_columns:
        text = (
            df[column]
            .fillna("")
            .astype(str)
        )

        character_count = text.str.len()

        word_count = text.apply(
            lambda value: len(tokenize_text(value))
        )

        text_df[f"{column}_characters"] = (
            character_count
        )

        text_df[f"{column}_words"] = (
            word_count
        )

        vocabulary = set()

        for value in text:
            vocabulary.update(tokenize_text(value))

        field_statistics.append({
            "field": column,
            "mean_character_count":
                character_count.mean(),
            "median_character_count":
                character_count.median(),
            "mean_word_count":
                word_count.mean(),
            "median_word_count":
                word_count.median(),
            "empty_reports":
                int(text.str.strip().eq("").sum()),

            "vocabulary_size":
                len(vocabulary)
        })

    combined_text = (
        df[text_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    text_df["total_word_count"] = (
        combined_text.apply(
            lambda value: len(tokenize_text(value))
        )
    )

    text_df["total_character_count"] = (
        combined_text.str.len()
    )

    text_df.to_csv(
        TABLE_DIR / "report_text_lengths.csv",
        index=False
    )

    pd.DataFrame(field_statistics).to_csv(
        TABLE_DIR / "text_field_statistics.csv",
        index=False
    )

    class_statistics = (
        text_df.groupby(TARGET)[
            "total_word_count"
        ].agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max"
        ])
    )

    class_statistics.to_csv(
        TABLE_DIR / "text_statistics_by_class.csv"
    )

    token_counts = Counter()

    for text in combined_text:
        token_counts.update(tokenize_text(text))

    pd.DataFrame(
        token_counts.most_common(100),
        columns=["token", "frequency"]
    ).to_csv(
        TABLE_DIR / "word_frequencies.csv",
        index=False
    )

    # Report text length by class
    class_values = [

        text_df.loc[
            text_df[TARGET] == label,
            "total_word_count"
        ].values

        for label in CLASSES
    ]

    plt.figure(figsize=(11, 6))

    plt.boxplot(class_values)

    plt.xticks(
        range(1, len(CLASSES) + 1),
        CLASSES,
        rotation=20,
        ha="right"
    )

    plt.ylabel("Word Count")
    plt.title("Report Text Length by Reliability Class")

    save_figure("text_length_by_class.png")

    print("\n5.4 Report Text Analysis")

    print(class_statistics)

    return {

        "analyzed_text_columns": text_columns,

        "vocabulary_size": len(token_counts),

        "mean_report_word_count": float(
            text_df["total_word_count"].mean()
        ),

        "median_report_word_count": float(
            text_df["total_word_count"].median()
        )
    }

def analyze_execution_evidence(df, logs):

    event_counts = Counter(
        event["event_type"]
        for event in logs
    )

    event_distribution = pd.Series(
        event_counts,
        name="count"
    ).sort_values(ascending=False)

    event_distribution.to_csv(
        TABLE_DIR / "execution_event_distribution.csv"
    )

    plt.figure(figsize=(10, 6))

    event_distribution.plot(kind="bar")

    plt.ylabel("Number of Events")
    plt.title("Execution Event Distribution")
    plt.xticks(rotation=25, ha="right")

    save_figure("execution_event_distribution.png")

    evidence_columns = [

        "log_event_count",
        "test_start_count",
        "test_end_count",
        "assertion_event_count",
        "warning_event_count",
        "total_assertions",
        "passed_assertions",
        "failed_assertions",
        "unknown_assertions",
        "assertion_pass_rate",
        "assertion_failure_rate"
    ]

    available = df[
        df["direct_evidence_available"].eq(True)
    ].copy()

    available[evidence_columns].describe().T.to_csv(
        TABLE_DIR / "evidence_statistics.csv"
    )

    assertion_counts = pd.Series({

        "Passed":
            available["passed_assertions"].sum(),

        "Failed":
            available["failed_assertions"].sum(),

        "Unknown":
            available["unknown_assertions"].sum()
    })

    assertion_counts.to_csv(
        TABLE_DIR / "assertion_distribution.csv",
        header=["count"]
    )

    plt.figure(figsize=(8, 5))

    assertion_counts.plot(
        kind="bar",
        color=["#4C956C", "#C75C5C", "#D9A441"]
    )

    plt.ylabel("Assertion Observations")
    plt.title("Report-Linked Assertion Outcomes")
    plt.xticks(rotation=0)

    save_figure("assertion_analysis.png")

    print("\n5.5 Execution Evidence Analysis")

    print(event_distribution)

    print("\nReport-linked assertions:")
    print(assertion_counts)

    return {

        "event_distribution":
            dict(event_counts),

        "reports_with_direct_evidence":
            len(available),

        "reports_without_direct_evidence":
            len(df) - len(available),

        "passed_assertions":
            int(assertion_counts["Passed"]),

        "failed_assertions":
            int(assertion_counts["Failed"]),

        "unknown_assertions":
            int(assertion_counts["Unknown"])
    }

def analyze_classwise_evidence(df):

    features = [

        "log_event_count",
        "total_assertions",
        "passed_assertions",
        "failed_assertions",
        "assertion_pass_rate",
        "assertion_failure_rate",
        "has_failed_assertion",
        "has_terminal_event",
        "has_evidence_gap_event",
        "max_observed_retry_count",
        "exception_event_count",
        "http_client_error_count",
        "http_server_error_count",
        "browser_console_error_observation_count"
    ]

    features = [
        column
        for column in features
        if column in df.columns
    ]

    available = df[
        df["direct_evidence_available"].eq(True)
    ].copy()

    class_statistics = (
        available.groupby(TARGET)[features]
        .agg(["count", "mean", "median", "std"])
    )

    class_statistics.to_csv(
        TABLE_DIR / "classwise_evidence_statistics.csv"
    )

    availability = pd.crosstab(
        df[TARGET],
        df["direct_evidence_available"],
        normalize="index"
    ) * 100

    availability.to_csv(
        TABLE_DIR / "evidence_availability_by_class.csv"
    )

    # Mean evidence counts by class

    selected = [

        "total_assertions",
        "passed_assertions",
        "failed_assertions"
    ]

    means = (
        available.groupby(TARGET)[selected]
        .mean()
        .reindex(CLASSES)
    )

    means.plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.ylabel("Mean Count per Report")
    plt.title("Assertion Statistics by Reliability Class")
    plt.xticks(rotation=20, ha="right")

    save_figure("classwise_evidence.png")

    # Assertion pass rate comparison

    values = [

        available.loc[
            available[TARGET] == label,
            "assertion_pass_rate"
        ].dropna().values

        for label in CLASSES
    ]

    plt.figure(figsize=(11, 6))

    plt.boxplot(values)

    plt.xticks(
        range(1, len(CLASSES) + 1),
        CLASSES,
        rotation=20,
        ha="right"
    )

    plt.ylabel("Assertion Pass Rate")
    plt.title("Assertion Pass Rate by Reliability Class")

    save_figure("assertion_pass_rate_by_class.png")

    # Binary evidence observations

    binary_features = [

        "has_failed_assertion",
        "has_terminal_event",
        "has_evidence_gap_event"
    ]

    binary_means = (
        available.groupby(TARGET)[binary_features]
        .mean()
        .reindex(CLASSES)
        * 100
    )

    binary_means.to_csv(
        TABLE_DIR / "binary_evidence_by_class.csv"
    )

    binary_means.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.ylabel("Reports (%)")
    plt.title("Evidence Characteristics by Reliability Class")
    plt.xticks(rotation=20, ha="right")

    save_figure("evidence_characteristics_by_class.png")

    print("\n5.6 Class-wise Evidence Analysis")
    print(means)

    return {

        "analyzed_features": features,

        "mean_assertions_by_class":
            means.round(4).to_dict(),

        "binary_evidence_percentages":
            binary_means.round(4).to_dict()
    }

def analyze_terminal_and_retry(df):

    available = df[
        df["direct_evidence_available"].eq(True)
    ].copy()

    terminal_counts = pd.Series({

        "Terminal available": int(
            available["has_terminal_event"].sum()
        ),

        "Terminal unavailable": int(
            available["has_terminal_event"].eq(0).sum()
        )
    })

    terminal_counts.to_csv(
        TABLE_DIR / "terminal_statistics.csv",
        header=["report_count"]
    )

    terminal_by_class = pd.crosstab(
        available[TARGET],
        available["has_terminal_event"]
    ).reindex(
        index=CLASSES,
        columns=[0, 1],
        fill_value=0
    )

    terminal_by_class.columns = [
        "Terminal unavailable",
        "Terminal available"
    ]

    terminal_by_class.to_csv(
        TABLE_DIR / "terminal_by_class.csv"
    )

    terminal_by_class.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        color=["#D9A441", "#4C956C"]
    )

    plt.ylabel("Number of Reports")
    plt.title("Terminal Evidence Availability by Class")
    plt.xticks(rotation=20, ha="right")

    save_figure("terminal_analysis.png")

    retries = (
        available["max_observed_retry_count"]
        .dropna()
        .value_counts()
        .sort_index()
    )

    retries.to_csv(
        TABLE_DIR / "retry_distribution.csv",
        header=["report_count"]
    )

    if not retries.empty:

        plt.figure(figsize=(9, 5))

        retries.plot(kind="bar")

        plt.xlabel("Maximum Observed Retry Count")
        plt.ylabel("Number of Reports")
        plt.title("Retry Count Distribution")
        plt.xticks(rotation=0)

        save_figure("retry_analysis.png")

    print("\n5.7 Terminal and Retry Analysis")

    print(terminal_counts)

    print("\nRetry distribution:")
    print(retries)

    return {

        "reports_with_terminal":
            int(terminal_counts["Terminal available"]),

        "reports_without_terminal_among_available":
            int(terminal_counts["Terminal unavailable"]),

        "reports_with_multiple_terminals":
            int(available["multiple_terminal_events"].sum()),

        "reports_with_retries":
            int(available["has_retry"].eq(1).sum()),

        "reports_with_unknown_retry_count": int(
            available["max_observed_retry_count"]
            .isna()
            .sum()
        ),

        "terminal_selection_unresolved": int(
            (
                available["has_terminal_event"].eq(1)
                & available["terminal_selection_resolved"].eq(0)
            ).sum()
        )
    }

def analyze_error_evidence(df):

    available = df[
        df["direct_evidence_available"].eq(True)
    ].copy()

    error_features = {

        "exception_event_count":
            "Exceptions",

        "http_client_error_count":
            "HTTP 4xx",

        "http_server_error_count":
            "HTTP 5xx",

        "browser_console_error_observation_count":
            "Browser errors"
    }

    rows = []

    for column, name in error_features.items():

        observed = available[column].dropna()

        rows.append({

            "error_type": name,

            "total_observations":
                int(observed.sum()),

            "reports_with_error":
                int(observed.gt(0).sum()),

            "mean_count":
                float(observed.mean()),

            "report_percentage":
                observed.gt(0).sum()
                / len(available) * 100
        })

    statistics = pd.DataFrame(rows)

    statistics.to_csv(
        TABLE_DIR / "error_statistics.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    plt.bar(
        statistics["error_type"],
        statistics["reports_with_error"]
    )

    plt.ylabel("Reports with Observed Errors")
    plt.title("Technical Error Evidence Distribution")
    plt.xticks(rotation=15, ha="right")

    save_figure("error_distribution.png")

    error_presence = available[
        list(error_features.keys())
    ].gt(0).astype(float)

    error_presence[TARGET] = available[TARGET]

    classwise_errors = (
        error_presence.groupby(TARGET)
        .mean()
        .reindex(CLASSES)
        * 100
    )

    classwise_errors = classwise_errors.rename(
        columns=error_features
    )

    classwise_errors.to_csv(
        TABLE_DIR / "error_distribution_by_class.csv"
    )

    classwise_errors.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.ylabel("Reports with Observed Errors (%)")
    plt.title("Technical Error Evidence by Reliability Class")
    plt.xticks(rotation=20, ha="right")

    save_figure("error_distribution_by_class.png")

    print("\n5.8 Error Evidence Analysis")

    print(statistics.to_string(index=False))

    return statistics.to_dict(orient="records")

def analyze_feature_correlations(df, evidence):

    available = df[
        df["direct_evidence_available"].eq(True)
    ].copy()

    numeric_features = evidence.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    audit_only = [

        "candidate_event_count",
        "accepted_event_count",
        "conflicting_event_count",
        "unknown_owner_event_count",
        "missing_owner_event_count",
        "missing_provenance_event_count",
        "missing_owner_ratio",
        "missing_provenance_ratio",
        "evidence_gap_count",
        "has_evidence_gap_event"
    ]

    numeric_features = [

        column

        for column in numeric_features

        if column not in audit_only
        and column in available.columns
        and available[column].nunique() > 1
    ]

    numeric_data = available[numeric_features].astype(
        float
    )

    correlation = numeric_data.corr(
        method="pearson",
        min_periods=20
    )

    correlation.to_csv(
        TABLE_DIR / "feature_correlations.csv"
    )

    if not correlation.empty:

        size = max(
            12,
            len(correlation.columns) * 0.45
        )

        fig, ax = plt.subplots(
            figsize=(size, size)
        )

        image = ax.imshow(
            correlation.values,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            aspect="auto"
        )

        ax.set_xticks(
            range(len(correlation.columns))
        )

        ax.set_yticks(
            range(len(correlation.columns))
        )

        ax.set_xticklabels(
            correlation.columns,
            rotation=90,
            fontsize=8
        )

        ax.set_yticklabels(
            correlation.columns,
            fontsize=8
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Pearson Correlation"
        )

        ax.set_title(
            "Numerical Evidence Feature Correlations"
        )

        save_figure("feature_correlation.png")

    high_correlations = []

    for i, first in enumerate(correlation.columns):

        for second in correlation.columns[i + 1:]:

            value = correlation.loc[first, second]

            if pd.notna(value) and abs(value) >= 0.90:

                paired_count = int(
                    numeric_data[[first, second]]
                    .dropna()
                    .shape[0]
                )

                high_correlations.append({

                    "feature_1": first,

                    "feature_2": second,

                    "correlation": float(value),

                    "paired_observations": paired_count
                })

    pd.DataFrame(
        high_correlations,
        columns=[
            "feature_1",
            "feature_2",
            "correlation",
            "paired_observations"
        ]
    ).to_csv(
        TABLE_DIR / "highly_correlated_features.csv",
        index=False
    )

    print("\n5.9 Feature Correlation Analysis")

    print(
        "Highly correlated feature pairs:",
        len(high_correlations)
    )

    return {

        "numeric_features_analyzed":
            len(numeric_features),

        "high_correlation_pairs":
            high_correlations
    }

def normalize_text_for_duplicate_check(text):

    text = str(text).lower().strip()

    return re.sub(r"\s+", " ", text)


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    if value is pd.NA:

        return None

    return value


def generate_research_observations(summary):

    overview = summary["dataset_overview"]

    classes = summary["class_distribution"]

    missing = summary["missing_values"]

    evidence = summary["execution_evidence"]

    terminal = summary["terminal_retry"]

    observations = [

        "# Exploratory Data Analysis Observations",

        "## 1. Dataset overview",

        f"The dataset contains "
        f"{overview['total_reports']} QA reports "
        f"and {overview['total_execution_events']} "
        f"loaded execution events.",

        "## 2. Class distribution",

        f"Class distribution: "
        f"{classes['class_counts']}.",

        f"Class imbalance ratio: "
        f"{classes['imbalance_ratio']}.",

        "## 3. Missing values",

        f"{missing['columns_with_missing_values']} "
        f"columns contain missing values.",

        "Missing evidence must be distinguished "
        "from observed zero-valued evidence.",


        "## 4. Execution evidence",

        f"{evidence['reports_with_direct_evidence']} "
        f"reports have accepted direct execution evidence.",

        f"{evidence['reports_without_direct_evidence']} "
        f"reports have unresolved direct evidence.",

        "## 5. Class-wise evidence",

        "Class-wise assertion statistics and "
        "evidence availability were calculated. "
        "Differences require further interpretation "
        "and controlled model evaluation.",

        "## 6. Terminal and retry evidence",

        f"{terminal['reports_with_terminal']} "
        f"reports contain accepted terminal evidence.",

        f"{terminal['reports_with_retries']} "
        f"reports contain observed retry activity.",

        "## 7. Technical errors",

        "Exception, HTTP and browser console "
        "error observations were summarized.",

        "## 8. Feature correlations",

        f"{len(summary['feature_correlations']['high_correlation_pairs'])} "
        f"feature pairs exceeded the absolute "
        f"correlation threshold of 0.90.",


    ]

    output = "\n\n".join(observations)

    (
        OUTPUT_DIR / "eda_observations.md"
    ).write_text(
        output,
        encoding="utf-8"
    )

    summary["training_approved"] = False

    summary["analysis_scope"] = (
        "full_corpus_descriptive_eda"
    )

    summary["evidence_scope"] = (
        "canonical_and_real_batch_02_primary_execution"
    )

    with (
        OUTPUT_DIR / "eda_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_safe(summary),
            file,
            indent=2,
            allow_nan=False
        )

def exploratory_data_analysis():
    create_output_directories()
    reports, labels, evidence, logs, df = (load_datasets())
    summary = {}

    summary["dataset_overview"] = (
        analyze_dataset_overview(
            reports,
            labels,
            evidence,
            logs,
            df
        )
    )

    summary["class_distribution"] = (
        analyze_class_distribution(df)
    )

    summary["missing_values"] = (
        analyze_missing_values(df)
    )

    # summary["report_text"] = (
    #     analyze_report_text(df)
    # )

    summary["execution_evidence"] = (
        analyze_execution_evidence(df, logs)
    )

    summary["classwise_evidence"] = (
        analyze_classwise_evidence(df)
    )

    summary["terminal_retry"] = (
        analyze_terminal_and_retry(df)
    )

    summary["error_evidence"] = (
        analyze_error_evidence(df)
    )

    summary["feature_correlations"] = (
        analyze_feature_correlations(df, evidence)
    )

    generate_research_observations(summary)

    print("\n" + "=" * 70)
    print("PHASE 5 - EDA COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print("Figures:", FIGURE_DIR)
    print("Tables:", TABLE_DIR)
    print(
        "Summary:",
        OUTPUT_DIR / "eda_summary.json"
    )
    print(
        "Observations:",
        OUTPUT_DIR / "eda_observations.md"
    )


if __name__ == "__main__":

    exploratory_data_analysis()
