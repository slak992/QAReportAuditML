
import pandas as pd

#As we have two datsets one for qa_reports_corrected and another for label_manifest_corrected, it is required to check both dataset agrees

def validate_report_label_consistency(

    reports: pd.DataFrame,

    labels: pd.DataFrame

) -> dict:

    report_ids = set(
        reports["report_id"]
    )

    label_ids = set(
        labels["report_id"]
    )

    missing_labels = report_ids - label_ids

    orphan_labels = label_ids - report_ids

    merged = reports[[

        "report_id",

        "execution_id",

        "final_adjudicated_label"

    ]].merge(

        labels[[

            "report_id",

            "execution_id",

            "final_label"

        ]],

        on="report_id",

        how="inner",

        suffixes=("_report", "_label"),

        validate="one_to_one"

    )

    label_match = (

        merged["final_adjudicated_label"].notna()

        & merged["final_label"].notna()

        & merged["final_adjudicated_label"].eq(
            merged["final_label"]
        ).fillna(False)

    )

    label_mismatches = merged[~label_match]

    execution_match = (

        merged["execution_id_report"].notna()

        & merged["execution_id_label"].notna()

        & merged["execution_id_report"].eq(
            merged["execution_id_label"]
        ).fillna(False)

    )

    execution_mismatches = merged[
        ~execution_match
    ]

    summary = {

        "report_count": len(reports),

        "label_count": len(labels),

        "matched_reports": len(merged),

        "missing_label_count": len(missing_labels),

        "orphan_label_count": len(orphan_labels),

        "label_mismatch_count": len(label_mismatches),

        "execution_mismatch_count":
            len(execution_mismatches)

    }

    summary["validation_passed"] = (

        not missing_labels

        and not orphan_labels

        and label_mismatches.empty

        and execution_mismatches.empty

    )

    return summary
