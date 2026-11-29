
import pandas as pd

from src.evidence.execution_index import (
    build_execution_index
)

from src.evidence.ownership_validator import (
    get_primary_execution_evidence
)

from src.evidence.event_parser import (
    extract_event_features
)

from src.evidence.assertion_parser import (
    extract_assertion_features
)

from src.evidence.terminal_parser import (
    extract_terminal_features
)

from src.evidence.error_parser import (
    extract_error_features
)

from src.evidence.retry_parser import (
    extract_retry_features
)

from src.evidence.completeness_parser import (
    extract_completeness_features
)

from src.utils.logger import get_logger


logger = get_logger(__name__)


def extract_evidence_features(

    reports: pd.DataFrame,

    logs: list[dict]

) -> pd.DataFrame:

    execution_index = build_execution_index(
        logs
    )

    evidence_rows = []

    for _, report in reports.iterrows():

        events, ownership = (
            get_primary_execution_evidence(
                report,
                execution_index
            )
        )

        features = {

            "report_id":
                report["report_id"],

            "execution_id":
                report["execution_id"],

            "test_case_id":
                report["test_case_id"],

            "data_origin":
                report["data_origin"]
        }

        features.update(
            ownership
        )

        features.update(
            extract_event_features(events)
        )

        features.update(
            extract_assertion_features(events)
        )

        features.update(
            extract_terminal_features(events)
        )

        features.update(
            extract_error_features(events)
        )

        features.update(
            extract_retry_features(events)
        )

        features.update(
            extract_completeness_features(events)
        )

        evidence_rows.append(
            features
        )

    evidence_df = pd.DataFrame(
        evidence_rows
    )

    if len(evidence_df) != len(reports):

        raise ValueError(
            "Evidence row count does not match "
            "QA report count"
        )

    if evidence_df["report_id"].duplicated().any():

        raise ValueError(
            "Duplicate report IDs in evidence dataset"
        )

    logger.info(
        "Extracted evidence for %s reports",
        len(evidence_df)
    )

    logger.info(
        "Evidence dataset contains %s columns",
        len(evidence_df.columns)
    )

    return evidence_df
