
from pathlib import Path

# Project root (one level above src)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw_data" / "crossCulturalDeception.2014"

# Processed dataset
DATASET_PATH = DATA_DIR / "crossCulturalDeception2014.csv"
SPLITS_DIR = DATA_DIR / "splits"

# Results
RESULTS_DIR = PROJECT_ROOT / "results"

# BERT
BERT_OUTPUT_DIR = RESULTS_DIR / "bert"
BERT_DIR = BERT_OUTPUT_DIR / "model"
BERT_EVALUATION_DIR = BERT_OUTPUT_DIR / "evaluation"
BERT_PREDICTIONS_DIR = BERT_EVALUATION_DIR / "predictions"

# Logistic Regression baseline
BASELINE_OUTPUT_DIR = RESULTS_DIR / "baseline"
BASELINE_DIR = BASELINE_OUTPUT_DIR / "model"
BASELINE_EVALUATION_DIR = BASELINE_OUTPUT_DIR / "evaluation"
BASELINE_PREDICTIONS_DIR = BASELINE_EVALUATION_DIR / "predictions"

# Model cache
CACHE_DIR = RESULTS_DIR / "hf_cache"

# Plots
PLOT_DIR = RESULTS_DIR / "plots"


def main():

    print(f"\nProject path: {PROJECT_ROOT}")
    print(f"Data path: {DATA_DIR}")
    print(f"Raw data path: {RAW_DATA_DIR}")
    print(f"Results path: {RESULTS_DIR}")

    print("\nRaw data directory exists:", RAW_DATA_DIR.exists())
    print("Splits directory exists:", SPLITS_DIR.exists())

    print("\nBaseline model path:", BASELINE_DIR)
    print("Baseline model exists:", BASELINE_DIR.exists())

    print("\nBERT model path:", BERT_DIR)
    print("BERT model exists:", BERT_DIR.exists())


if __name__ == "__main__":
    main()
