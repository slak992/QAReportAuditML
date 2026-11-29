
import json
from pathlib import Path

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

from src.ingestion.report_loader import load_reports
from src.ingestion.log_loader import load_execution_logs

from src.ingestion.schema_validator import (
    validate_execution_logs
)

from src.evidence.evidence_extractor import (
    extract_evidence_features
)


logger = get_logger(__name__)


def main():

    config = load_config(
        "configs/data_config.yaml"
    )
    paths = config["paths"]

    
    # STEP 1: LOAD QA REPORTS
   

    reports = load_reports(
        paths["validated_reports"]
    )

    
    # STEP 2: LOAD EXECUTION LOGS

    canonical_logs = load_execution_logs(
        paths["validated_logs"]
    )

    real_logs = load_execution_logs(
        paths["real_batch_02_logs"]
    )

    
    # STEP 3: VALIDATE BOTH SOURCES

    schema_path = paths[
        "execution_log_schema"
    ]

    canonical_errors = validate_execution_logs(
        canonical_logs,
        schema_path
    )

    real_errors = validate_execution_logs(
        real_logs,
        schema_path
    )

    if canonical_errors or real_errors:

        raise ValueError(
            "Execution log schema validation failed"
        )

    
    # STEP 4: CHECK EXECUTION OVERLAP
    

    canonical_ids = {

        event["execution_id"]

        for event in canonical_logs
    }

    real_ids = {

        event["execution_id"]

        for event in real_logs
    }

    overlap = canonical_ids & real_ids

    if overlap:

        raise ValueError(

            f"Found {len(overlap)} overlapping "
            "execution IDs between sources"

        )

    
    # STEP 5: VERIFY REAL EVIDENCE MATCHING
    

    report_pairs = set(

        zip(
            reports["execution_id"],
            reports["test_case_id"]
        )

    )

    real_pairs = {

        (
            event["execution_id"],
            event["test_case_id"]
        )

        for event in real_logs
    }

    unmatched_pairs = real_pairs - report_pairs

    if unmatched_pairs:

        raise ValueError(

            f"Found {len(unmatched_pairs)} real "
            "execution/test-case pairs without "
            "matching curated reports"

        )

    
    # STEP 6: COMBINE EXECUTION LOGS
    

    combined_logs = (
        canonical_logs + real_logs
    )

    logger.info(
        "Canonical events: %s",
        len(canonical_logs)
    )

    logger.info(
        "Real execution events: %s",
        len(real_logs)
    )

    logger.info(
        "Combined events: %s",
        len(combined_logs)
    )

    
    # STEP 7: SAVE COMBINED LOGS
    

    combined_path = Path(
        paths["combined_logs"]
    )

    combined_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with combined_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for event in combined_logs:

            file.write(
                json.dumps(
                    event,
                    ensure_ascii=False
                ) + "\n"
            )

    
    # STEP 8: EXTRACT EVIDENCE FEATURES
    

    evidence = extract_evidence_features(
        reports,
        combined_logs
    )

    
    # STEP 9: TRACK EVIDENCE SOURCE
    

    def identify_source(row):

        if not row["direct_evidence_available"]:
            return "unresolved"

        execution_id = row["execution_id"]

        if execution_id in canonical_ids:
            return "canonical"

        if execution_id in real_ids:
            return "real_batch_02"

        return "unresolved"

    evidence["evidence_source"] = evidence.apply(
        identify_source,
        axis=1
    )

    
    # STEP 10: SAVE EVIDENCE FEATURES
    

    output_path = Path(
        paths["evidence"]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    evidence.to_csv(
        output_path,
        index=False
    )

    
    # STEP 11: GENERATE SUMMARY
    

    available = evidence[
        "direct_evidence_available"
    ].astype(bool)

    summary = {

        "total_reports":
            len(reports),

        "canonical_events":
            len(canonical_logs),

        "additional_real_events":
            len(real_logs),

        "total_execution_events":
            len(combined_logs),

        "unique_loaded_executions":
            len(canonical_ids | real_ids),

        "overlapping_execution_ids":
            len(overlap),

        "unmatched_real_execution_pairs":
            len(unmatched_pairs),

        "canonical_schema_errors":
            len(canonical_errors),

        "real_schema_errors":
            len(real_errors),

        "evidence_rows":
            len(evidence),

        "evidence_columns":
            len(evidence.columns),

        "reports_with_loaded_direct_evidence":
            int(available.sum()),

        "reports_without_loaded_direct_evidence":
            int((~available).sum()),

        "reports_with_failed_assertions":
            int(
                evidence["has_failed_assertion"].sum()
            ),

        "reports_with_terminal_events":
            int(
                evidence["has_terminal_event"].sum()
            ),

        "reports_with_multiple_terminal_events":
            int(
                evidence["multiple_terminal_events"].sum()
            ),

        "reports_with_evidence_gaps":
            int(
                evidence["has_evidence_gap_event"].sum()
            ),

        "reports_with_conflicting_evidence":
            int(
                (evidence["conflicting_event_count"] > 0).sum()
            ),

        "evidence_source_distribution":
            evidence["evidence_source"]
            .value_counts()
            .to_dict(),

        "evidence_scope":
            "canonical_and_real_batch_02_primary_execution",

        "real_evidence_integration_completed":

            bool(
                (evidence["evidence_source"] == "real_batch_02").sum()
                == 170
            ),

        "related_execution_integration_completed":
            False,

        "training_approved":
            False
    }

    summary_path = Path(
        "data/interim/"
        "evidence_extraction_summary.json"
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
        "Evidence saved to %s",
        output_path
    )


if __name__ == "__main__":

    main()
