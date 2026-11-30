from scripts.error_analysis import error_analysis
from scripts.exploratory_data_analysis import exploratory_data_analysis
from scripts.extract_evidence import extract_evidence
from scripts.extract_scenario_evidence import extract_scenario_evidence
from scripts.prepare_dataset import prepare_dataset
from scripts.train_baselines import train_baseline
from scripts.validate_data import validate_data
if __name__ == "__main__":
    validate_data()
    extract_evidence()
    extract_scenario_evidence()
    exploratory_data_analysis()
    prepare_dataset()
    SUPPORTED_EXPERIMENTS = (
        "A_report_only",
        "B_primary_numerical",
        "C_primary_textual",
        "D_primary_hybrid",
    )
    for experiment in SUPPORTED_EXPERIMENTS:
        train_baseline(experiment)
    error_analysis()

