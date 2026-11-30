
import json
from pathlib import Path

import pandas as pd

from src.utils.config_loader import load_config

from src.utils.logger import get_logger

from src.ingestion.report_loader import load_reports

from src.ingestion.log_loader import load_execution_logs

from src.evidence.scenario_evidence_extractor import (
    extract_scenario_features
)


logger = get_logger(__name__)
OUTPUT_DIR = Path("data/interim")

#This function is to extract the scenario evidence of test isntances
def extract_scenario_evidence():

    config = load_config(
        "configs/data_config.yaml"
    )
    paths = config["paths"]
    reports = load_reports(
        paths["validated_reports"]
    )
    # logs = load_execution_logs(
    #     paths["combined_logs"]
    # )


    features, relationships = (
        extract_scenario_features(
            load_reports(paths["validated_reports"]),
            load_execution_logs(paths["combined_logs"])
        )
    )

    # report coverage validation
    assert len(features) == len(reports)
    assert features["report_id"].is_unique
    assert set(features["report_id"]) == set(
        reports["report_id"]
    )

    # VALIDATE IDENTIFIERS
    identifier_check = reports[

        [
            "report_id",
            "execution_id",
            "test_case_id"
        ]

    ].merge(

        features[

            [
                "report_id",
                "execution_id",
                "test_case_id"
            ]
        ],

        on="report_id",

        suffixes=("_report", "_scenario"),

        validate="one_to_one"
    )

    for column in [
        "execution_id",
        "test_case_id"
    ]:

        assert (

            identifier_check[
                f"{column}_report"
            ]

            == identifier_check[
                f"{column}_scenario"
            ]

        ).all()

    # validate assertion counts
    available = features[
        features["scenario_evidence_available"]
    ]

    assert (

        available["scenario_total_assertions"]
        == (
            available["scenario_passed_assertions"]
            + available["scenario_failed_assertions"]
            + available["scenario_unknown_assertions"]
        )
    ).all()

    # assertion pass rate assertion

    rates = features[
        "scenario_assertion_pass_rate"
    ].dropna()

    assert rates.between(0, 1).all()

    # validate relationship counts
    assert (
        features["referenced_execution_count"]
        == (

            features["related_execution_count"]

            + features[
                "missing_related_execution_count"
            ]

            + features[
                "unresolved_related_execution_count"
            ]
        )

    ).all()
    # prohibited = {
    #
    #     "final_adjudicated_label",
    #     "original_ground_truth_label",
    #     "actual_result"
    #
    # }
    prohibited = {

        "final_adjudicated_label",
        "original_ground_truth_label",
        "actual_result",
        "review_reason",
        "factual_contradiction_flag",
        "coverage_gap_flag"
    }

    assert not (
        set(features.columns) & prohibited
    )
    #save the output
    OUTPUT_DIR.mkdir( parents=True,
        exist_ok=True
    )

    features.to_csv(
        OUTPUT_DIR / "scenario_evidence_features.csv",
        index=False
    )
    relationships.to_csv(
        OUTPUT_DIR / "report_execution_relationships.csv",
        index=False
    )
    primary_text_available = (
        features["primary_execution_evidence_text"]
        .fillna("")
        .str.strip()

        .ne("")
    )
    related_text_available = (
        features["related_execution_evidence_text"]
        .fillna("")

        .str.strip()

        .ne("")
    )

    # summary if sneario extraction
    summary = {
        "total_reports":
            len(reports),

        "scenario_feature_rows":
            len(features),

        "scenario_feature_columns":
            len(features.columns),

        "reports_with_primary_evidence_text":
            int(primary_text_available.sum()),

        "reports_with_comparison_references":

            int(features["referenced_execution_count"].gt(0)
                .sum()
            ),

        "reports_with_attributed_related_executions":

            int(

                features["related_execution_count"]

                .gt(0)

                .sum()
            ),

        "reports_with_related_evidence_text":
            int(related_text_available.sum()),

        "total_comparison_references":

            int(

                features["referenced_execution_count"].sum()
            ),

        "total_attributed_related_references":

            int(

                features["related_execution_count"].sum()
            ),

        "missing_related_references":

            int(

                features[
                    "missing_related_execution_count"
                ].sum()
            ),

        "unresolved_related_references":

            int(

                features[
                    "unresolved_related_execution_count"].sum()
            ),

        "reports_with_mixed_execution_outcomes":

            int(

                features["scenario_mixed_outcomes"].eq(1).sum()
            ),

        "relationship_status_distribution":

            relationships[
                "relationship_status"
            ].value_counts().to_dict()

            if not relationships.empty

            else {},

        "structural_validation_passed":
            True,

        "temporal_relevance_verified":
            False,

        "configuration_coverage_verified":
            False,

        "training_approved":
            False
    }

    summary_path = (
        OUTPUT_DIR
        / "scenario_evidence_summary.json"
    )

    with summary_path.open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=2
        )

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    logger.info(
        "Scenario evidence extraction completed")


if __name__ == "__main__":
    extract_scenario_evidence()
