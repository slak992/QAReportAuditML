import json
from pathlib import Path

from src.ingestion.report_loader import load_reports
from src.ingestion.log_loader import load_execution_logs
from src.ingestion.schema_validator import (
    validate_execution_logs
)
from src.utils.config_loader import load_config


def main():

    config = load_config("configs/data_config.yaml")

    reports = load_reports(
        config["paths"]["reports"]
    )

    logs = load_execution_logs(
        config["paths"]["execution_logs"]
    )

    errors = validate_execution_logs(
        logs,
        "data/schemas/execution_log_schema.json"
    )

    if errors:

        Path("data/interim").mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            "data/interim/validation_errors.json",
            "w"
        ) as file:

            json.dump(errors, file, indent=2)

        raise ValueError(
            f"{len(errors)} validation errors found"
        )

    reports.to_csv(
        "data/interim/validated_reports.csv",
        index=False
    )

    with open(
        "data/interim/validated_logs.jsonl",
        "w",
        encoding="utf-8"
    ) as file:

        for record in logs:
            file.write(json.dumps(record) + "\n")

    print("Data validation completed successfully.")


if __name__ == "__main__":
    main()