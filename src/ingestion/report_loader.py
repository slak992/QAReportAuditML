
from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger(__name__)


REQUIRED_COLUMNS = [

    "report_id",
    "execution_id",
    "test_case_id",
    "module",
    "test_description",
    "expected_result",
    "reported_status",
    "reported_summary",
    "reported_error_message",
    "execution_duration_ms",
    "data_origin",
    "final_adjudicated_label",
    "review_tier",
    "review_status",
    "training_eligible"

]


IDENTIFIER_COLUMNS = [

    "report_id",
    "execution_id",
    "test_case_id"

]


def load_reports(file_path: str) -> pd.DataFrame:

    path = Path(file_path)

    # Step 1: Verify that the file exists
    if not path.is_file():

        raise FileNotFoundError(
            f"QA report file not found: {path}"
        )

    # Step 2: Read the CSV
    reports = pd.read_csv(

        path,

        dtype={
            "report_id": "string",
            "execution_id": "string",
            "test_case_id": "string"
        },

        low_memory=False

    )

    # Step 3: Verify required columns
    missing_columns = (

        set(REQUIRED_COLUMNS)
        - set(reports.columns)

    )

    if missing_columns:

        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # Step 4: Validate identifiers
    for column in IDENTIFIER_COLUMNS:

        missing = (

            reports[column].isna()

            | reports[column].str.strip().eq("")

        )

        if missing.any():

            raise ValueError(
                f"{missing.sum()} missing values "
                f"in {column}"
            )

    # Step 5: Detect duplicate report IDs
    duplicates = reports[
        reports["report_id"].duplicated(
            keep=False
        )
    ]

    if not duplicates.empty:

        raise ValueError(
            f"{len(duplicates)} rows contain "
            f"duplicate report IDs"
        )

    # Step 6: Display dataset information
    logger.info(
        "Loaded %s QA reports",
        len(reports)
    )

    logger.info(
        "Dataset contains %s columns",
        len(reports.columns)
    )

    return reports
