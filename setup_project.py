from pathlib import Path
ROOT = Path(__file__).resolve().parent

directories = [
    "data/raw/synthetic",
    "data/raw/real",
    "data/annotations",
    "data/interim",
    "data/processed",
    "data/schemas",

    "configs",

    "src/ingestion",
    "src/evidence",
    "src/preprocessing",
    "src/features",
    "src/models",
    "src/training",
    "src/experiments",
    "src/evaluation",
    "src/explainability",
    "src/visualization",
    "src/utils",

    "notebooks",
    "scripts",
    "tests/fixtures",

    "artifacts/models",
    "artifacts/vectorizers",
    "artifacts/preprocessors",
    "artifacts/manifests",

    "results/E1_report_only",
    "results/E2_report_and_logs",
    "results/E3_logs_only",
    "results/E4_report_and_raw_logs",
    "results/comparison",

    "figures/eda",
    "figures/evaluation",
    "figures/explainability",

    "docs",
]

for directory in directories:
    path = ROOT / directory
    path.mkdir(parents=True, exist_ok=True)

    if directory.startswith("src/"):
        (path / "__init__.py").touch(exist_ok=True)

(ROOT / "src/__init__.py").touch(exist_ok=True)
