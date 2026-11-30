import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import (
    TfidfVectorizer
)
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier

from sklearn.naive_bayes import (
    MultinomialNB,
    ComplementNB
)

from sklearn.linear_model import LogisticRegression

from sklearn.svm import LinearSVC

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

#Loading the model configuration
with open(
    "configs/model_config.yaml",
    encoding="utf-8"
) as file:

    CONFIG = yaml.safe_load(file)

DATASET_ROOT = Path(CONFIG["dataset_root"])
TARGET = CONFIG["target_column"]
CLASSES = CONFIG["classes"]
SEED = CONFIG["random_state"]
N_JOBS = CONFIG["n_jobs"]

#Loading the experimental data from V4 folder
def load_experiment(experiment):
    folder = DATASET_ROOT / experiment
    with (
        folder / "feature_manifest.json"
    ).open(encoding="utf-8") as file:

        manifest = json.load(file)
    predictors = manifest["predictors"]
    assert manifest["target"] == TARGET

    expected_columns = (
        manifest["identifier_columns"]
        + predictors
        + [TARGET]
    )

    assignment = pd.read_csv(
        DATASET_ROOT / "split_assignment.csv",
        dtype=str,
        keep_default_na=False
    )

    datasets = {}

    # Test and real holdout are deliberately
    # not loaded during model selection.
    for partition in ["train", "val"]:
        df = pd.read_csv(
            folder / f"{partition}.csv",
            keep_default_na=False
        )

        datasets[partition] = df

    return datasets, predictors

# Prepare model inputs df by combining the data
#from columns mentioned in config file
def prepare_inputs(df, predictors):

    X = df[predictors].copy()
    report_columns = [
        column
        for column in CONFIG[
            "text"
        ]["report_columns"]
        if column in predictors
    ]

    categorical_columns = [
        column
        for column in CONFIG[
            "text"
        ]["categorical_columns"]
        if column in predictors
    ]

    evidence_columns = [
        column

        for column in CONFIG[
            "text"
        ]["evidence_columns"]
        if column in predictors
    ]

    numerical_columns = [

        column

        for column in predictors

        if column not in (

            report_columns

            + categorical_columns

            + evidence_columns
        )
    ]

    # Combine report text while preserving
    # the identity of each report field.

    X["report_text"] = X[report_columns].apply(

        lambda row: "\n".join(

            f"{column}: {row[column]}"

            for column in report_columns
        ),

        axis=1
    )

    X = X.drop(columns=report_columns)

    text_columns = [

        "report_text"

    ] + evidence_columns

    for column in text_columns:

        X[column] = (

            X[column]

            .fillna("")

            .astype(str)
        )

    for column in categorical_columns:
        X[column] = (
            X[column]
            .fillna("")
            .astype(str)
            .replace("", "UNKNOWN")
        )

    for column in numerical_columns:
        X[column] = pd.to_numeric(
            X[column].replace("", np.nan),
            errors="raise"
        )

    y = df[TARGET].copy()

    feature_types = {

        "text":
            text_columns,

        "categorical":
            categorical_columns,

        "numerical":
            numerical_columns
    }

    return X, y, feature_types



def build_vectorizer(representation):

    text_config = CONFIG["text"]

    word_options = {

        "analyzer": "word",
        "lowercase": True,
        "token_pattern": r"(?u)\b\w+\b",
        "min_df": text_config["min_df"],
        "max_features":
            text_config["word_max_features"],
        "sublinear_tf": True,

        "norm": "l2"
    }

    character_options = {

        "analyzer": "char",

        "ngram_range": (3, 5),

        "lowercase": True,

        "min_df": text_config["min_df"],

        "max_features":
            text_config["char_max_features"],

        "sublinear_tf": True,

        "norm": "l2"
    }

    if representation == "T1_word_unigram":
        return TfidfVectorizer(
            ngram_range=(1, 1),
            **word_options
        )

    if representation == "T2_word_bigram":
        return TfidfVectorizer(
            ngram_range=(1, 2),
            **word_options
        )

    if representation == "T3_character":
        return TfidfVectorizer(
            **character_options
        )

    if representation == "T4_word_character":
        return FeatureUnion([
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    **word_options
                )
            ),

            (

                "character",

                TfidfVectorizer(
                    **character_options
                )
            )
        ])
    raise ValueError(
        f"Unknown representation: {representation}"
    )


def build_feature_pipeline(
    X_train,
    feature_types,
    representation
):

    transformers = []

    # Separate text channels prevent unrelated
    # feature sources from sharing one vocabulary.

    for column in feature_types["text"]:

        if not X_train[column].str.strip().ne("").any():
            continue
        transformers.append((
            column,

            build_vectorizer(representation),

            column
        ))

    if feature_types["categorical"]:

        categorical_pipeline = OneHotEncoder(
            handle_unknown="ignore"
        )

        transformers.append((
            "categorical",
            categorical_pipeline,

            feature_types["categorical"]
        ))
    if feature_types["numerical"]:
        numerical_pipeline = Pipeline([

            (

                "imputer",

                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True
                )
            ),

            (
                "scaler",
                StandardScaler(
                    with_mean=False
                )
            )
        ])

        transformers.append((
            "numerical",
            numerical_pipeline,
            feature_types["numerical"]
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
        n_jobs=N_JOBS
    )

#model factory
def build_models(has_numerical):

    models = {
        "dummy_majority":
            DummyClassifier(
                strategy="most_frequent"
            ),
        "logistic_regression":
            LogisticRegression(
                C=CONFIG[
                    "logistic_regression"
                ]["C"],
                max_iter=CONFIG[
                    "logistic_regression"
                ]["max_iter"],

                random_state=SEED
            ),

        "logistic_regression_balanced":

            LogisticRegression(
                C=CONFIG[
                    "logistic_regression"
                ]["C"],
                max_iter=CONFIG[
                    "logistic_regression"
                ]["max_iter"],
                class_weight="balanced",
                random_state=SEED
            ),

        "linear_svm":
            LinearSVC(
                C=CONFIG["linear_svm"]["C"],
                max_iter=CONFIG[
                    "linear_svm"
                ]["max_iter"],

                random_state=SEED
            ),

        "linear_svm_balanced":

            LinearSVC(

                C=CONFIG["linear_svm"]["C"],

                max_iter=CONFIG[
                    "linear_svm"
                ]["max_iter"],

                class_weight="balanced",

                random_state=SEED
            )
    }

    # Naive Bayes is restricted to
    # nonnegative text/categorical inputs.

    if not has_numerical:

        models["multinomial_nb"] = MultinomialNB(

            alpha=CONFIG["naive_bayes"]["alpha"]
        )

        models["complement_nb"] = ComplementNB(

            alpha=CONFIG["naive_bayes"]["alpha"]
        )

    else:

        from lightgbm import LGBMClassifier

        for name, weight in [

            ("unweighted", None),

            ("balanced", "balanced")
        ]:

            models[
                f"random_forest_{name}"
            ] = RandomForestClassifier(

                **CONFIG["random_forest"],

                class_weight=weight,

                random_state=SEED,

                n_jobs=N_JOBS
            )

            models[
                f"lightgbm_{name}"
            ] = LGBMClassifier(

                **CONFIG["lightgbm"],

                class_weight=weight,

                random_state=SEED,

                n_jobs=N_JOBS,

                verbosity=-1
            )

    return models

# --------------------------------------------------
# 8. MODEL EVALUATION
# --------------------------------------------------

def evaluate_predictions(y_true, predictions):

    return {

        "accuracy":

            accuracy_score(
                y_true,
                predictions
            ),

        "macro_f1":

            f1_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="macro",
                zero_division=0
            ),

        "weighted_f1":

            f1_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="weighted",
                zero_division=0
            ),

        "macro_precision":

            precision_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="macro",
                zero_division=0
            ),

        "macro_recall":

            recall_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
    }

#Train on experiment

def train_experiment(experiment, datasets, predictors):
    # Always use the entire training partition (P1_full).
    train = datasets["train"].copy()
    val = datasets["val"].copy()

    if set(train[TARGET]) != set(CLASSES):
        raise ValueError("Training partition does not contain all classes")

    X_train, y_train, feature_types = (
        prepare_inputs(train, predictors)
    )

    X_val, y_val, _ = (
        prepare_inputs(val, predictors)
    )

    output_dir = (

        Path(CONFIG["results_root"])

        / experiment

        / "P1_full"
    )

    model_dir = (

        Path(CONFIG["models_root"])

        / experiment

        / "P1_full"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)

    print("Experiment:", experiment)
    print("Training dataset: Full training set (P1_full)")
    print("Training rows:", len(train))
    print("Validation rows:", len(val))
    print("\nTraining class distribution:")

    print(y_train.value_counts())

    results = []

    best = None

    has_numerical = bool(

        feature_types["numerical"]
    )

    representations = CONFIG[
        "text"
    ]["representations"]

    for representation in representations:

        models = build_models(
            has_numerical
        )

        for model_name, classifier in models.items():

            # Dummy predictions do not depend
            # on text representation.

            if model_name == "dummy_majority":

                if representation != representations[0]:

                    continue

            # Limit tree experiments initially
            # to word unigram/bigram features.

            if model_name.startswith((

                "random_forest",

                "lightgbm"

            )):

                if representation != "T2_word_bigram":

                    continue

            feature_pipeline = build_feature_pipeline(

                X_train,

                feature_types,

                representation
            )

            pipeline = Pipeline([

                ("features", feature_pipeline),

                ("classifier", classifier)
            ])

            print(

                "\nTraining:",

                model_name,

                "|",

                representation,

                flush=True
            )

            with threadpool_limits(limits=N_JOBS):

                pipeline.fit(
                    X_train,
                    y_train
                )

                predictions = pipeline.predict(
                    X_val
                )

            metrics = evaluate_predictions(

                y_val,

                predictions
            )

            result = {

                "experiment": experiment,

                "population": "P1_full",

                "model": model_name,

                "representation": representation,

                "train_rows": len(train),

                "validation_rows": len(val),

                **metrics
            }

            results.append(result)

            print(

                "Accuracy:",

                round(metrics["accuracy"], 4),

                "| Macro-F1:",

                round(metrics["macro_f1"], 4)
            )

            # Select by validation macro-F1,
            # then weighted-F1 and accuracy.

            rank = (

                metrics["macro_f1"],

                metrics["weighted_f1"],

                metrics["accuracy"]
            )

            if best is None or rank > best["rank"]:

                best = {

                    "rank": rank,

                    "pipeline": pipeline,

                    "predictions": predictions.copy(),

                    "result": result.copy()
                }

            # Save intermediate results so that
            # completed trials are not lost.

            pd.DataFrame(results).to_csv(

                output_dir / "model_comparison.csv",

                index=False
            )

    #saving best validation model

    comparison = pd.DataFrame(results).sort_values(

        [

            "macro_f1",

            "weighted_f1",

            "accuracy"
        ],

        ascending=False
    )

    comparison.to_csv(

        output_dir / "model_comparison.csv",

        index=False
    )

    joblib.dump(

        best["pipeline"],

        model_dir / "best_model.joblib"
    )

    predictions = best["predictions"]

    report = classification_report(

        y_val,

        predictions,

        labels=CLASSES,

        output_dict=True,

        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(

        output_dir / "classification_report.csv"
    )

    matrix = confusion_matrix(

        y_val,

        predictions,

        labels=CLASSES
    )

    pd.DataFrame(

        matrix,

        index=CLASSES,

        columns=CLASSES

    ).to_csv(

        output_dir / "confusion_matrix.csv"
    )

    pd.DataFrame({

        "report_id":

            val["report_id"].to_numpy(),

        "actual_label":

            y_val.to_numpy(),

        "predicted_label":

            predictions

    }).to_csv(

        output_dir / "validation_predictions.csv",

        index=False
    )

    summary = {

        "best_model": best["result"],

        "predictors": predictors,

        "feature_types": feature_types,

        "input_preparation":
            "prepare_inputs",

        "total_trials": len(results),

        "evaluation_partition": "val",

        "test_evaluated": False,

        "real_holdout_evaluated": False,

        "exploratory_experiment": True,

        "training_approved": False
    }

    with (

        output_dir / "training_summary.json"

    ).open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=2
        )

    print("\nBEST VALIDATION MODEL")

    print(

        json.dumps(

            best["result"],

            indent=2
        )
    )

    return comparison

# --------------------------------------------------
# 11. MAIN EXECUTION
# --------------------------------------------------

SUPPORTED_EXPERIMENTS = (
    "A_report_only",
    "B_primary_numerical",
    "C_primary_textual",
    "D_primary_hybrid",
)

def train_baseline(experiment="A_report_only"):
    if experiment not in SUPPORTED_EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")

    datasets, predictors = load_experiment(experiment)

    print("\nExperiment:", experiment)
    print("Predictors:", predictors)
    print("Training rows:", len(datasets["train"]))
    print("Validation rows:", len(datasets["val"]))

    comparison = train_experiment(experiment, datasets, predictors)

    print("\nTOP 10 VALIDATION RESULTS")
    print(comparison[[
        "model",
        "representation",
        "accuracy",
        "macro_f1",
        "weighted_f1",
    ]].head(10).to_string(index=False))

    print("\nBASELINE TRAINING COMPLETED")
    return comparison

if __name__ == "__main__":
    train_baseline()
