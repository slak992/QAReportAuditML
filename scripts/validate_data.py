import json
from pathlib import Path
from src.ingestion.report_loader import load_reports
from src.ingestion.log_loader import load_execution_logs
from src.ingestion.schema_validator import (
    validate_execution_logs
)
from src.utils.config_loader import load_config

def validate_data():
    config = load_config("configs/data_config.yaml")
    #QA Reports
    reports = load_reports(
        config["paths"]["reports"]
    )
    #Execution Logs
    logs = load_execution_logs(
        config["paths"]["execution_logs"]
    )
    #checking for errors
    errors = validate_execution_logs(
        logs,
        "data/schemas/execution_log_schema.json"
    )
    if errors:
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
