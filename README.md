# QA Report Audit ML

**Applied machine learning for reliable software test reporting**

This research project investigates whether automated QA reports are supported by execution evidence. It combines report-level features, structured execution-log evidence and text features to compare classification approaches.

## Research workflow

1. Validate report inputs and execution logs against the expected schema.
2. Extract evidence and scenario evidence.
3. Perform exploratory data analysis and prepare the dataset.
4. Compare report-only, numerical, textual and hybrid feature configurations.
5. Train baseline classifiers and analyze prediction errors.

## Technology

Python, pandas, NumPy, scikit-learn, LightGBM, PyYAML and Matplotlib. The baseline implementation includes dummy classifiers, Naive Bayes, logistic regression, linear SVM and random forest; evaluation code includes accuracy, precision, recall, F1 and confusion matrices.

## Repository structure

| Path | Purpose |
| --- | --- |
| `configs/` | Data, feature and model configuration |
| `data/schemas/` | Input data schemas |
| `scripts/` | Validation, evidence extraction, EDA, training and error analysis |
| `src/` | Ingestion, features, modeling and preprocessing modules |
| `main.py` | End-to-end pipeline entry point |
| `requirements.txt` | Python dependencies |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Review [data configuration](configs/data_config.yaml) and supply the required report and execution-log inputs before running `python main.py`. The public repository contains code and schemas, not the complete research dataset or trained model artifacts; reproducing the results requires the corresponding inputs and configuration. Execution has not been independently verified as part of this documentation update.

## Project context

Academic machine-learning research at the intersection of AI and software quality engineering. The objective is to evaluate evidence-based report reliability, not to certify software correctness.

