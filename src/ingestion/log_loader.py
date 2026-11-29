
import json
from pathlib import Path

from src.utils.logger import get_logger


logger = get_logger(__name__)


def load_execution_logs(file_path: str) -> list[dict]:

    path = Path(file_path)

    # Step 1: Verify file existence
    if not path.is_file():

        raise FileNotFoundError(
            f"Execution log file not found: {path}"
        )

    records = []

    # Step 2: Open the JSONL file
    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        # Step 3: Read one event at a time
        for line_number, line in enumerate(file, 1):

            # Ignore empty lines
            if not line.strip():

                continue

            try:

                record = json.loads(line)

            except json.JSONDecodeError as error:

                raise ValueError(

                    f"Invalid JSON at line {line_number}: "
                    f"{error.msg}"

                ) from error

            # Step 4: Verify JSON object type
            if not isinstance(record, dict):

                raise ValueError(

                    f"Expected a JSON object "
                    f"at line {line_number}"

                )

            records.append(record)

    # Step 5: Prevent empty input
    if not records:

        raise ValueError(
            f"No execution events found in {path}"
        )

    logger.info(
        "Loaded %s execution events",
        len(records)
    )

    return records
