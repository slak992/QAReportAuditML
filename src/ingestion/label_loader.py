
from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger(__name__)
#These are the labels expected for this dataset
ALLOWED_LABELS = {
    "SUPPORTED",
    "INCORRECT",
    "SUSPICIOUS",
    "INSUFFICIENT_EVIDENCE"

}


REQUIRED_COLUMNS = [
    "report_id",
    "execution_id",
    "original_ground_truth_label",
    "final_label",
    "review_tier",
    "training_eligible"

]

#Function to check the labels against each test instance
def load_labels(file_path: str) -> pd.DataFrame:

    path = Path(file_path)

    if not path.is_file():

        raise FileNotFoundError(path)

    labels = pd.read_csv(

        path,

        dtype={
            "report_id": "string",
            "execution_id": "string"
        },

        low_memory=False

    )

    missing_columns = (

        set(REQUIRED_COLUMNS)
        - set(labels.columns)

    )

    if missing_columns:

        raise ValueError(
            f"Missing label columns: "
            f"{sorted(missing_columns)}"
        )

    for column in ["report_id", "execution_id"]:

        if (
            labels[column].isna().any()
            or labels[column].str.strip().eq("").any()
        ):

            raise ValueError(
                f"Missing identifiers in {column}"
            )

    if labels["report_id"].duplicated().any():

        raise ValueError(
            "Duplicate report IDs in label manifest"
        )

    invalid_labels = labels[

        ~labels["final_label"].isin(
            ALLOWED_LABELS
        )

    ]

    if not invalid_labels.empty:

        raise ValueError(
            f"Found {len(invalid_labels)} "
            f"invalid final labels"
        )

    logger.info(
        "Loaded %s label records",
        len(labels)
    )

    return labels
