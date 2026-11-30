
import json
from pathlib import Path

import pandas as pd


from src.utils.config_loader import load_config

from src.preprocessing.feature_selector import (

    get_report_features,
    get_evidence_features,
    validate_feature_policy
)

from src.preprocessing.text_preprocessor import (
    preprocess_text_columns,
    remove_generation_boilerplate
)

from src.preprocessing.dataset_splitter import (

    find_exact_duplicate_groups,

    find_near_duplicate_pairs,

    build_execution_dependencies,

    validate_candidate_split
)


OUTPUT_DIR = Path(
    "results/preprocessing"
)


def read_csv(path):

    return pd.read_csv(

        path,

        low_memory=False,

        dtype={

            "report_id": str,

            "execution_id": str,

            "test_case_id": str
        }
    )



def merge_evidence(reports, evidence):

    keys = [
        "report_id",
        "execution_id",
        "test_case_id"
    ]

    assert reports["report_id"].is_unique

    assert evidence["report_id"].is_unique

    assert set(reports["report_id"]) == set(
        evidence["report_id"]
    )

    reports = reports.copy()
    evidence = evidence.copy()

    overlap = (
        set(reports.columns)
        & set(evidence.columns)
    ) - set(keys)

    allowed_overlap = {
        "data_origin"
    }

    unexpected_overlap = (
        overlap - allowed_overlap
    )

    if unexpected_overlap:

        raise ValueError(
            "Unexpected overlapping columns: "
            f"{sorted(unexpected_overlap)}"
        )

    for column in sorted(overlap):

        comparison = reports[
            keys + [column]
        ].merge(

            evidence[keys + [column]],

            on=keys,

            suffixes=("_report", "_evidence"),

            validate="one_to_one"
        )

        assert len(comparison) == len(reports)

        report_values = comparison[
            f"{column}_report"
        ]

        evidence_values = comparison[
            f"{column}_evidence"
        ]

        both_available = (
            report_values.notna()
            & evidence_values.notna()
        )

        conflicts = (
            both_available
            & (report_values != evidence_values)
        )

        if conflicts.any():

            raise ValueError(
                f"Conflicting values for {column}: "
                f"{int(conflicts.sum())} reports"
            )

        print(
            f"Overlapping metadata validated: {column}"
        )

        print(
            "Missing report metadata:",
            int(report_values.isna().sum())
        )

        print(
            "Missing evidence metadata:",
            int(evidence_values.isna().sum())
        )

        # Preserve the original report metadata.
        # Remove the duplicate evidence column.

        evidence = evidence.drop(
            columns=[column]
        )

    result = reports.merge(

        evidence,

        on=keys,

        how="inner",

        validate="one_to_one"
    )

    assert len(result) == len(reports)

    return result


def export_experimental_datasets(
    df,
    split,
    experiments,
    feature_config
):

    output_dir = Path(
        "data/processed/v4_candidate"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    target = feature_config["target_column"]

    identifiers = feature_config[
        "identifier_columns"
    ]

    split_columns = [

        "report_id",

        "split",

        "original_split",

        "closed_group_key",

        "is_evidence_quality_subset"
    ]

    # Validate partition information

    assert split["report_id"].is_unique

    assert set(split["report_id"]) == set(
        df["report_id"]
    )

    assert not split["split"].isna().any()

    master = df.merge(

        split[split_columns],

        on="report_id",

        how="inner",

        validate="one_to_one"
    )

    assert len(master) == len(df)

    assert master["report_id"].is_unique

    # Remove known synthetic boilerplate
    # from textual evidence only.

    evidence_text_columns = [

        "primary_execution_evidence_text",

        "related_execution_evidence_text",

        "execution_evidence_text"
    ]

    cleaning_summary = {}

    for column in evidence_text_columns:

        before = (
            master[column]
            .fillna("")
            .astype(str)
        )

        after = before.map(
            remove_generation_boilerplate
        )

        cleaning_summary[column] = int(
            (before != after).sum()
        )

        master[column] = after

    # Save audit master dataset.
    # This file contains metadata and is NOT
    # intended to be passed directly to models.

    master.to_csv(

        output_dir / "master_dataset.csv",

        index=False
    )

    # Save candidate partition assignments

    split.to_csv(

        output_dir / "split_assignment.csv",

        index=False
    )

    # Preserve evidence quality subset metadata

    evidence_quality_subset = master.loc[

        master["is_evidence_quality_subset"]
        == True,

        [

            "report_id",

            target,

            "split",

            "is_evidence_quality_subset"
        ]
    ]

    assert len(evidence_quality_subset) == 75

    assert evidence_quality_subset[
        "split"
    ].eq("val").all()

    evidence_quality_subset.to_csv(

        output_dir
        / "evidence_quality_diagnostic_subset.csv",

        index=False
    )

    # Generate experimental datasets

    partition_names = [

        "train",

        "val",

        "test",

        "real_holdout"
    ]

    export_summary = {}

    for experiment, predictors in (
        experiments.items()
    ):

        experiment_dir = (
            output_dir / experiment
        )

        experiment_dir.mkdir(

            parents=True,

            exist_ok=True
        )

        selected_columns = (

            identifiers

            + predictors

            + [target]
        )

        assert len(selected_columns) == len(
            set(selected_columns)
        )

        export_summary[experiment] = {

            "predictor_count":
                len(predictors),

            "predictors":
                predictors,

            "partitions":
                {},

            "training_approved":
                False,

            "scenario_relevance_verified":
                False
                if experiment == "E_scenario_hybrid"
                else None
        }

        exported_ids = set()

        for partition in partition_names:

            partition_df = master.loc[

                master["split"] == partition,

                selected_columns

            ].copy()

            assert partition_df[
                "report_id"
            ].is_unique

            current_ids = set(

                partition_df["report_id"]
            )

            assert not (
                exported_ids & current_ids
            )

            exported_ids.update(
                current_ids
            )

            partition_df.to_csv(

                experiment_dir
                / f"{partition}.csv",

                index=False
            )

            export_summary[experiment][
                "partitions"
            ][partition] = {

                "rows":
                    len(partition_df),

                "columns":
                    len(partition_df.columns),

                "class_distribution":

                    partition_df[target]

                    .value_counts()

                    .to_dict()
            }

            print(

                experiment,

                "|",

                partition,

                "| Shape:",

                partition_df.shape
            )

        assert exported_ids == set(
            master["report_id"]
        )

        # Explicit list of model predictors

        with (

            experiment_dir
            / "feature_manifest.json"

        ).open(

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                {

                    "experiment":
                        experiment,

                    "predictors":
                        predictors,

                    "target":
                        target,

                    "identifier_columns":
                        identifiers,

                    "training_approved":
                        False
                },

                file,

                indent=2
            )

    summary = {

        "dataset_version":
            "v4_candidate",

        "total_reports":
            len(master),

        "master_dataset_columns":
            len(master.columns),

        "partition_distribution":

            master["split"]
            .value_counts()
            .to_dict(),

        "experimental_configurations":
            export_summary,

        "evidence_quality_diagnostic_subset":
            len(evidence_quality_subset),

        "boilerplate_cleaning":
            cleaning_summary,

        "reports_removed":
            0,

        "labels_modified":
            0,

        "candidate_dataset_exported":
            True,

        "training_approved":
            False
    }

    with (

        output_dir / "dataset_manifest.json"

    ).open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=2
        )

    return summary


def prepare_final_split(
    reports,
    exact_groups,
    near_pairs,
    execution_dependencies,
    target
):
    split_path = Path(
        "data/splits/split_assignment_v4_candidate.csv"
    )

    # Load the final split assignment
    final_split = read_csv(split_path)

    # Validate only the final split
    summary, violations, distribution = (
        validate_candidate_split(
            reports,
            final_split,
            exact_groups,
            near_pairs,
            execution_dependencies,
            target
        )
    )

    # Stop if the split is invalid
    if not summary["structurally_acceptable"]:
        raise ValueError(
            "Final split failed structural validation"
        )

    if summary["dependency_violations"] != 0:
        raise ValueError(
            "Cross-partition dependencies detected"
        )

    # Save validation results
    violations.to_csv(
        OUTPUT_DIR / "final_split_violations.csv",
        index=False
    )

    distribution.to_csv(
        OUTPUT_DIR / "final_split_class_distribution.csv"
    )

    print("\nFinal split distribution:")
    print(distribution)

    return final_split, summary



def prepare_dataset():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    data_config = load_config(
        "configs/data_config.yaml"
    )
    feature_config = load_config(
        "configs/feature_config.yaml"
    )
    paths = data_config["paths"]
    target = feature_config["target_column"]

    #Loading all data
    reports = read_csv(
        paths["validated_reports"]
    )
    primary = read_csv(
        paths["evidence"]
    )
    scenario = read_csv(
        "data/interim/"
        "scenario_evidence_features.csv"
    )
    relationships = pd.read_csv(
        "data/interim/"
        "report_execution_relationships.csv",
        dtype=str
    )

    #Merginf the evidences
    df = merge_evidence(
        reports,
        primary
    )

    df = merge_evidence(
        df,
        scenario
    )

    assert df["report_id"].is_unique
    print("Combined Dataset shape:", df.shape)

    # Validate the existing features
    feature_summary = (
        validate_feature_policy(
            df,
            feature_config
        )
    )
    report_features = get_report_features(
        feature_config
    )

    primary_numerical = get_evidence_features(
        feature_config
    )
    primary_text = feature_config[
        "textual_evidence_features"
    ]["primary"]

    related_text = feature_config[
        "textual_evidence_features"
    ]["related"]

    scenario_numerical = feature_config[
        "scenario_evidence_features"
    ]["numerical"]

    report_text = feature_config[
        "report_features"
    ]["text"]

    # 4 differnet Experimental configruations

    experiments = {

        "A_report_only":

            report_features,

        "B_primary_numerical":

            report_features

            + primary_numerical,

        "C_primary_textual":

            report_features

            + primary_text,

        "D_primary_hybrid":

            report_features

            + primary_numerical

            + primary_text,

        "E_scenario_hybrid":

            report_features

            + primary_numerical

            + primary_text

            + related_text

            + scenario_numerical
    }

    forbidden = set(
        feature_config["identifier_columns"]
        + feature_config["audit_only_columns"]
        + feature_config["hold_features"]
        + feature_config["redundant_features"]
        + feature_config.get(
            "scenario_audit_only_columns",
            []
        )

        + [target, "final_label"]
    )

    for name, features in experiments.items():

        if len(features) != len(set(features)):

            raise ValueError(
                f"Duplicate predictors: {name}"
            )

        if set(features) - set(df.columns):

            raise ValueError(

                f"Missing features in {name}: "

                f"{set(features) - set(df.columns)}"
            )

        if set(features) & forbidden:

            raise ValueError(

                f"Forbidden features in {name}: "

                f"{set(features) & forbidden}"
            )

        print(
            name,
            "| Predictors:",
            len(features)
        )

    # text normalization
    df = preprocess_text_columns(df,
        report_text
        + primary_text
        + related_text
    )

   #Exact duplicate analysis
    print("\nExact Duplicate Analysis")
    exact_groups = find_exact_duplicate_groups(

        df,
        report_text
    )
    repeated_reports = sum(
        len(group)
        for group in exact_groups
    )

    label_lookup = dict(zip(

        df["report_id"],

        df[target]
    ))

    mixed_label_groups = sum(

        len({

            label_lookup[report_id]

            for report_id in group

        }) > 1

        for group in exact_groups
    )

    print(
        "Repeated text reports:",
        repeated_reports
    )

    print(
        "Exact duplicate groups:",
        len(exact_groups)
    )

    print(
        "Mixed-label duplicate groups:",
        mixed_label_groups
    )

    duplicate_rows = []

    for index, group in enumerate(
        exact_groups
    ):

        for report_id in group:

            duplicate_rows.append({

                "duplicate_group_id":
                    index,

                "report_id":
                    report_id,

                target:
                    label_lookup[report_id]
            })

    pd.DataFrame(

        duplicate_rows,

        columns=[
            "duplicate_group_id",
            "report_id",
            target
        ]
    ).to_csv(
        OUTPUT_DIR
        / "exact_duplicate_groups.csv",
        index=False
    )

    # Near duplicate analysys

    print("Near-Duplicate Analysis")
    near_pairs = find_near_duplicate_pairs(

        df,
        report_text,
        threshold=feature_config.get(
            "preprocessing",
            {}

        ).get(

            "near_duplicate_threshold",

            0.95
        )
    )

    near_pairs.to_csv(

        OUTPUT_DIR
        / "near_duplicate_pairs.csv",

        index=False
    )
    print(
        "Near-duplicate pairs:",
        len(near_pairs)
    )
    # execution dependancies

    execution_dependencies = (
        build_execution_dependencies(
            reports,
            relationships
        )
    )
    shared_executions = sum(
        len(report_ids) > 1
        for report_ids in (
            execution_dependencies.values()
        )
    )
    print(
        "\nShared execution dependencies:",
        shared_executions
    )


    # Prepare and validate the final split

    final_split, split_summary = prepare_final_split(
        reports,
        exact_groups,
        near_pairs,
        execution_dependencies,
        target
    )

    # Generate model-ready datasets

    export_summary = export_experimental_datasets(
        df,
        final_split,
        experiments,
        feature_config
    )

    print("\nCandidate dataset export completed")



    # Save preparation summary

    summary = {
        "total_reports": len(df),
        "combined_columns": len(df.columns),
        "feature_selection": feature_summary,
        "experimental_configurations": {
            name: len(features)
            for name, features in experiments.items()
        },
        "exact_duplicate_reports": repeated_reports,
        "exact_duplicate_groups": len(exact_groups),
        "mixed_label_duplicate_groups": int(
            mixed_label_groups
        ),
        "near_duplicate_pairs": len(near_pairs),
        "shared_execution_dependencies": shared_executions,
        "candidate_split_validation": {
            "split_assignment_v4_candidate": split_summary
        },

        "selected_split": "split_assignment_v4_candidate",
        "reports_removed": 0,
        "candidate_dataset_exported": True,
        "dataset_export": export_summary,
        "training_approved": False
    }

    with (
        OUTPUT_DIR / "preprocessing_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(summary, file, indent=2)

    print("\nPHASE 6 - DATASET PREPARATION COMPLETED")



if __name__ == "__main__":

    prepare_dataset()
