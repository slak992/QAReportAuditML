
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from src.utils.logger import get_logger


logger = get_logger(__name__)


def load_schema(schema_path: str) -> dict:

    path = Path(schema_path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Schema file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        schema = json.load(file)

    # Verify that the schema itself is valid
    Draft202012Validator.check_schema(schema)

    return schema


def validate_execution_logs(

    records: list[dict],

    schema_path: str

) -> list[dict]:

    schema = load_schema(schema_path)

    validator = Draft202012Validator(schema)

    validation_errors = []

    for index, record in enumerate(records):

        errors = list(
            validator.iter_errors(record)
        )

        for error in errors:

            validation_errors.append({

                "record_index": index,

                "execution_id":
                    record.get("execution_id"),

                "event_sequence":
                    record.get("event_sequence"),

                "event_type":
                    record.get("event_type"),

                "field":
                    ".".join(
                        str(part)
                        for part in error.absolute_path
                    ),

                "validation_rule":
                    error.validator,

                "error_message":
                    error.message

            })

    logger.info(
        "Validated %s execution events",
        len(records)
    )

    logger.info(
        "Found %s schema validation errors",
        len(validation_errors)
    )

    return validation_errors
