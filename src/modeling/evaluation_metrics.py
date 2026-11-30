
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    log_loss,
    confusion_matrix
)


# --------------------------------------------------
# CLASS CONFIGURATION
# --------------------------------------------------

CLASSES = [
    "SUPPORTED",
    "INCORRECT",
    "SUSPICIOUS",
    "INSUFFICIENT_EVIDENCE"
]


# Illustrative misclassification cost matrix.
# Rows represent actual labels.
# Columns represent predicted labels.

COST_MATRIX = np.array([
    [0, 2, 1, 1],
    [5, 0, 2, 2],
    [4, 2, 0, 1],
    [5, 2, 1, 0]
], dtype=float)


# --------------------------------------------------
# 1. CLASSIFICATION METRICS
# --------------------------------------------------

def evaluate_classification(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) == 0:
        raise ValueError("Empty evaluation dataset")

    if len(y_true) != len(y_pred):
        raise ValueError("Prediction count mismatch")

    if not set(y_true).issubset(CLASSES):
        raise ValueError("Unknown actual labels")

    if not set(y_pred).issubset(CLASSES):
        raise ValueError("Unknown predicted labels")

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    # Incorrectly approved reports.

    false_supported = int(
        (
            (y_true != "SUPPORTED")
            & (y_pred == "SUPPORTED")
        ).sum()
    )

    actual_unsupported = int(
        (y_true != "SUPPORTED").sum()
    )

    predicted_supported = int(
        (y_pred == "SUPPORTED").sum()
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES
    )

    total_cost = float(
        (matrix * COST_MATRIX).sum()
    )

    return {

        "accuracy":
            float(accuracy),

        "classification_error_rate":
            float(1 - accuracy),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=CLASSES,
                    average="macro",
                    zero_division=0
                )
            ),

        "weighted_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=CLASSES,
                    average="weighted",
                    zero_division=0
                )
            ),

        "macro_precision":
            float(
                precision_score(
                    y_true,
                    y_pred,
                    labels=CLASSES,
                    average="macro",
                    zero_division=0
                )
            ),

        "macro_recall":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    labels=CLASSES,
                    average="macro",
                    zero_division=0
                )
            ),

        "mcc":
            float(
                matthews_corrcoef(
                    y_true,
                    y_pred
                )
            ),

        "cohen_kappa":
            float(
                cohen_kappa_score(
                    y_true,
                    y_pred,
                    labels=CLASSES
                )
            ),

        "false_supported":
            false_supported,

        "false_supported_rate":
            false_supported / actual_unsupported
            if actual_unsupported else None,

        "false_approval_fraction":
            false_supported / predicted_supported
            if predicted_supported else None,

        "illustrative_total_cost":
            total_cost,

        "illustrative_mean_cost":
            total_cost / len(y_true)
    }


# --------------------------------------------------
# 2. EXPECTED CALIBRATION ERROR
# --------------------------------------------------

def expected_calibration_error(
    y_true,
    probabilities,
    n_bins=10
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    predicted_indices = probabilities.argmax(
        axis=1
    )

    predicted_labels = np.array(CLASSES)[
        predicted_indices
    ]

    confidence = probabilities.max(
        axis=1
    )

    correct = (
        predicted_labels == y_true
    ).astype(float)

    bin_edges = np.linspace(
        0,
        1,
        n_bins + 1
    )

    ece = 0.0

    for i in range(n_bins):

        lower = bin_edges[i]

        upper = bin_edges[i + 1]

        if i == 0:

            mask = (
                (confidence >= lower)
                & (confidence <= upper)
            )

        else:

            mask = (
                (confidence > lower)
                & (confidence <= upper)
            )

        if not mask.any():
            continue

        bin_accuracy = correct[mask].mean()

        bin_confidence = confidence[
            mask
        ].mean()

        bin_weight = mask.mean()

        ece += bin_weight * abs(
            bin_accuracy - bin_confidence
        )

    return float(ece)


# --------------------------------------------------
# 3. PROBABILITY-BASED METRICS
# --------------------------------------------------

def evaluate_probabilities(
    y_true,
    probabilities,
    probability_classes
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    probability_classes = list(
        probability_classes
    )

    if len(y_true) == 0:
        raise ValueError("Empty evaluation dataset")

    if not set(y_true).issubset(CLASSES):
        raise ValueError("Unknown actual labels")

    if (
        len(probability_classes) != len(CLASSES)
        or set(probability_classes) != set(CLASSES)
    ):
        raise ValueError(
            "Probability classes do not match"
        )

    # Align probability columns.

    indices = [
        probability_classes.index(label)
        for label in CLASSES
    ]

    probabilities = probabilities[:, indices]

    assert probabilities.shape == (
        len(y_true),
        len(CLASSES)
    )

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )

    # One-hot encoding of actual labels.

    actual = np.zeros_like(
        probabilities
    )

    for row, label in enumerate(y_true):

        actual[
            row,
            CLASSES.index(label)
        ] = 1.0

    squared_errors = (
        actual - probabilities
    ) ** 2

    mse = float(
        squared_errors.mean()
    )

    rmse = float(
        np.sqrt(mse)
    )

    brier = float(
        squared_errors.sum(axis=1).mean()
    )

    # Align class order for sklearn log loss.

    sorted_classes = sorted(CLASSES)

    sorted_indices = [
        CLASSES.index(label)
        for label in sorted_classes
    ]

    return {

        "probability_mse":
            mse,

        "probability_rmse":
            rmse,

        "multiclass_brier_score":
            brier,

        "log_loss":
            float(
                log_loss(
                    y_true,
                    probabilities[:, sorted_indices],
                    labels=sorted_classes
                )
            ),

        "expected_calibration_error":
            expected_calibration_error(
                y_true,
                probabilities
            )
    }
