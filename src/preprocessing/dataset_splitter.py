
import json
import re
import unicodedata

from collections import defaultdict

import pandas as pd

from sklearn.feature_extraction.text import (
    HashingVectorizer
)


INVALID_GROUP_VALUES = {

    "",

    "NOT_APPLICABLE",

    "NONE",

    "UNKNOWN",

    "N/A",

    "NAN",

    "NULL",

    "<NA>"
}


EXPECTED_PARTITIONS = {
    "train",
    "val",
    "test",
    "real_holdout"
}

OPTIONAL_PARTITIONS = {
    "evidence_quality_eval"
}

# NORMALIZE GROUPING VALUES


def normalize_group_value(value):

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.upper() in INVALID_GROUP_VALUES:
        return None

    return value


# NORMALIZE REPORT TEXT FOR DUPLICATE CHECKS


def normalize_duplicate_text(value):

    if pd.isna(value):
        return ""

    text = unicodedata.normalize(
        "NFC",
        str(value)
    )

    return re.sub(
        r"\s+",
        " ",
        text.lower()
    ).strip()


def build_report_text(df, text_columns):

    normalized = df[text_columns].apply(

        lambda series: series.map(
            normalize_duplicate_text
        )
    )

    combined = normalized.apply(

        lambda row: json.dumps(
            row.tolist(),
            ensure_ascii=False
        ),

        axis=1
    )

    has_text = normalized.ne("").any(axis=1)

    return combined.where(
        has_text,
        ""
    )


# EXACT DUPLICATE DEPENDENCIES


def find_exact_duplicate_groups(
    df,
    text_columns
):

    text = build_report_text(
        df,
        text_columns
    )

    groups = defaultdict(list)

    for report_id, value in zip(
        df["report_id"],
        text
    ):

        if value:

            groups[value].append(
                report_id
            )

    return [

        report_ids

        for report_ids in groups.values()

        if len(report_ids) > 1
    ]


# NEAR-DUPLICATE DETECTION


def find_near_duplicate_pairs(
    df,
    text_columns,
    threshold=0.95,
    batch_size=256
):

    text = build_report_text(
        df,
        text_columns
    )

    # HashingVectorizer avoids learning a corpus-wide
    # vocabulary or IDF statistics.

    vectorizer = HashingVectorizer(

        analyzer="char",
        ngram_range=(3, 5),
        n_features=2 ** 20,
        alternate_sign=False,
        lowercase=False,
        norm="l2"
    )

    matrix = vectorizer.transform(
        text.tolist()
    )

    report_ids = df["report_id"].tolist()

    text_values = text.tolist()

    pairs = []

    for start in range(
        0,
        len(df),
        batch_size
    ):

        stop = min(
            start + batch_size,
            len(df)
        )

        similarities = (

            matrix[start:stop]

            @ matrix.T
        ).tocoo()

        for row, column, score in zip(

            similarities.row,

            similarities.col,

            similarities.data
        ):

            first = start + row

            second = column

            if second <= first:
                continue

            if score < threshold:
                continue

            if not text_values[first]:
                continue

            if not text_values[second]:
                continue

            # Exact duplicates are handled separately.

            if (
                text_values[first]
                == text_values[second]
            ):
                continue

            pairs.append({

                "report_id_1":
                    report_ids[first],

                "report_id_2":
                    report_ids[second],

                "similarity":
                    float(min(score, 1.0))
            })

    return pd.DataFrame(

        pairs,

        columns=[

            "report_id_1",

            "report_id_2",

            "similarity"
        ]
    )


# SHARED EXECUTION DEPENDENCIES


def build_execution_dependencies(
    reports,
    relationships
):

    execution_reports = defaultdict(set)

    primary_ids = dict(zip(

        reports["report_id"],

        reports["execution_id"]
    ))

    for report_id, execution_id in (
        primary_ids.items()
    ):

        execution_reports[
            execution_id
        ].add(report_id)

    for row in relationships.to_dict(
        "records"
    ):

        report_id = row["report_id"]

        if report_id not in primary_ids:

            raise ValueError(
                f"Unknown report: {report_id}"
            )

        if (
            primary_ids[report_id]
            != row["primary_execution_id"]
        ):

            raise ValueError(
                "Primary execution mismatch"
            )

        if row["relationship_status"] in {

            "ATTRIBUTED_CANDIDATE",

            "ACCEPTED"
        }:

            execution_reports[
                row["related_execution_id"]
            ].add(report_id)

    return execution_reports


# VALIDATE PARTITION ASSIGNMENTS


def validate_candidate_split(

    reports,

    split,

    exact_groups,

    near_pairs,

    execution_dependencies,

    target_column
):

    if not split["report_id"].is_unique:

        raise ValueError(
            "Duplicate report IDs in split"
        )

    if set(split["report_id"]) != set(
        reports["report_id"]
    ):

        raise ValueError(
            "Split does not contain all report IDs"
        )

    if split["split"].isna().any():

        raise ValueError(
            "Missing partition assignment"
        )

    actual_partitions = set(split["split"])

    missing_partitions = (
            EXPECTED_PARTITIONS - actual_partitions
    )

    unexpected_partitions = (
            actual_partitions
            - EXPECTED_PARTITIONS
            - OPTIONAL_PARTITIONS
    )

    if missing_partitions or unexpected_partitions:
        raise ValueError(
            f"Missing partitions: {missing_partitions}; "
            f"Unexpected partitions: {unexpected_partitions}"
        )

    label_check = reports[

        ["report_id", target_column]

    ].merge(

        split[

            ["report_id", target_column]

        ],

        on="report_id",

        suffixes=("_report", "_split"),

        validate="one_to_one"
    )

    if not (

        label_check[
            f"{target_column}_report"
        ]

        == label_check[
            f"{target_column}_split"
        ]

    ).all():

        raise ValueError(
            "Label mismatch in split assignment"
        )

    assignments = dict(zip(

        split["report_id"],

        split["split"]
    ))

    violations = []

    def check_dependency(
        dependency_type,
        dependency_id,
        report_ids
    ):

        partitions = {

            assignments[report_id]

            for report_id in report_ids
        }

        if len(partitions) > 1:

            violations.append({

                "dependency_type":
                    dependency_type,

                "dependency_id":
                    str(dependency_id),

                "report_count":
                    len(report_ids),

                "partitions":
                    "|".join(sorted(partitions)),

                "report_ids":
                    "|".join(sorted(report_ids))
            })

    # EXISTING CLOSED DEPENDENCY GROUPS

    if "closed_group_key" in split.columns:

        valid = split[
            split["closed_group_key"]
            .map(normalize_group_value)
            .notna()
        ]

        for key, group in valid.groupby(
            "closed_group_key"
        ):

            check_dependency(

                "existing_closed_group",

                key,

                group["report_id"].tolist()
            )

    # GROUPING ATTRIBUTES

    grouping_columns = [

        "test_case_id",

        "template_family_id",

        "execution_family_id",

        "compatibility_group_id",

        "execution_batch_id",

        "referenced_artifact_id",

        "secondary_evidence_id"
    ]

    for column in grouping_columns:

        if column not in reports.columns:
            continue

        groups = defaultdict(list)

        for report_id, value in zip(

            reports["report_id"],

            reports[column]
        ):

            key = normalize_group_value(
                value
            )

            if key is not None:

                groups[key].append(
                    report_id
                )

        for key, report_ids in groups.items():

            check_dependency(

                column,

                key,

                report_ids
            )

    # EXACT DUPLICATES

    for index, report_ids in enumerate(
        exact_groups
    ):

        check_dependency(

            "exact_duplicate_text",

            index,

            report_ids
        )

    # NEAR DUPLICATES

    for row in near_pairs.to_dict(
        "records"
    ):

        check_dependency(

            "near_duplicate_text",

            row["report_id_1"]
            + ":"
            + row["report_id_2"],

            [

                row["report_id_1"],

                row["report_id_2"]
            ]
        )

    # SHARED EXECUTION EVIDENCE

    for execution_id, report_ids in (
        execution_dependencies.items()
    ):

        check_dependency(

            "shared_execution_evidence",

            execution_id,

            report_ids
        )

    violation_df = pd.DataFrame(

        violations,

        columns=[

            "dependency_type",

            "dependency_id",

            "report_count",

            "partitions",

            "report_ids"
        ]
    )

    class_distribution = pd.crosstab(

        split["split"],

        split[target_column]
    )

    classes = sorted(
        reports[target_column].unique()
    )

    class_distribution = (
        class_distribution.reindex(
            columns=classes,
            fill_value=0
        )
    )

    main_partition_classes_complete = all(

        (class_distribution.loc[name] > 0).all()

        for name in ["train", "val", "test"]
    )

    summary = {

        "total_reports":
            len(split),

        "partition_counts":

            split["split"]
            .value_counts()
            .to_dict(),

        "dependency_violations":
            len(violation_df),

        "violations_by_type":

            violation_df["dependency_type"]
            .value_counts()
            .to_dict(),

        "main_partition_classes_complete":

            bool(
                main_partition_classes_complete
            ),

        "dependency_validation_passed":

            bool(
                violation_df.empty
            ),

        "structurally_acceptable":

            bool(

                violation_df.empty

                and main_partition_classes_complete
            )
    }

    return (

        summary,

        violation_df,

        class_distribution
    )
