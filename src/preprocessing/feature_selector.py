
import pandas as pd

from src.utils.logger import get_logger


logger = get_logger(__name__)


def get_report_features(config):
    report_config = config["report_features"]
    text_features = report_config["text"]
    categorical_features = report_config["categorical"]
    return text_features + categorical_features


def get_evidence_features(config):

    return config["evidence_features"]["numerical"]


def validate_feature_policy(df, config):

    target = config["target_column"]
    identifiers = config["identifier_columns"]
    report_features = get_report_features(config)

    evidence_features = get_evidence_features(config)

    selected_features = (
        report_features + evidence_features
    )

    prohibited_features = set(

        config["audit_only_columns"]

        + config["hold_features"]

        + config["redundant_features"]

        + config["identifier_columns"]

        + [target]
    )

    # Check for duplicate predictor names

    if len(selected_features) != len(
        set(selected_features)
    ):

        raise ValueError(
            "Duplicate predictor names in configuration"
        )

    # Check required columns

    required_columns = (

        identifiers

        + [target]

        + selected_features
    )

    missing_columns = [

        column

        for column in required_columns

        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(

            f"Missing required columns: "
            f"{missing_columns}"
        )

    # Prevent prohibited columns from entering predictors

    prohibited_selected = (

        set(selected_features)

        & prohibited_features
    )

    if prohibited_selected:

        raise ValueError(

            f"Prohibited predictors selected: "
            f"{sorted(prohibited_selected)}"
        )

    logger.info(
        "Feature policy validation passed"
    )

    return {

        "report_feature_count":
            len(report_features),

        "evidence_feature_count":
            len(evidence_features),

        "combined_feature_count":
            len(selected_features),

        "missing_required_columns":
            missing_columns,

        "prohibited_predictors":
            sorted(prohibited_selected),

        "validation_passed":
            True,

        "training_approved":
            False
    }


def select_report_only_features(df, config):

    identifiers = config["identifier_columns"]

    target = config["target_column"]

    report_features = get_report_features(config)

    selected_columns = (

        identifiers

        + report_features

        + [target]
    )

    result = df[selected_columns].copy()

    logger.info(
        "Report-only candidate dataset shape: %s",
        result.shape
    )

    return result


def select_report_evidence_features(df, config):

    identifiers = config["identifier_columns"]

    target = config["target_column"]

    report_features = get_report_features(config)

    evidence_features = get_evidence_features(config)

    selected_columns = (

        identifiers

        + report_features

        + evidence_features

        + [target]
    )

    result = df[selected_columns].copy()

    logger.info(
        "Report-plus-evidence candidate dataset shape: %s",
        result.shape
    )

    return result
