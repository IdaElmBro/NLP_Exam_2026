
from pathlib import Path


# all the paths used in the project is saved here

# project root (one level above src)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# data
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw_data" / "crossCulturalDeception.2014"
DATASET_PATH = DATA_DIR / "crossCulturalDeception2014.csv"
CLEANED_DATASET_PATH = DATA_DIR / "cleaned_dataset.csv"
SPLITS_DIR = DATA_DIR / "splits"

# results
RESULTS_DIR = PROJECT_ROOT / "results"
PLOT_DIR = RESULTS_DIR / "plots"
TMP_DIR = RESULTS_DIR / "tmp"                          # trainer scratch folder
CACHE_DIR = RESULTS_DIR / "hf_cache"                   # model cache

# leave-one-topic-out experiment
EXPERIMENT_DIR = RESULTS_DIR / "topic_holdout"
PREDICTIONS_DIR = EXPERIMENT_DIR / "preds"
PER_RUN_METRICS_PATH = EXPERIMENT_DIR / "per_run_metrics.csv"
POOLED_METRICS_PATH = EXPERIMENT_DIR / "pooled_metrics.csv"
EMISSIONS_PATH = EXPERIMENT_DIR / "emissions.csv"      # written by CodeCarbon, one row per training run
TABLE_DIR = EXPERIMENT_DIR / "tables"


def get_run_dir(train_culture, holdout):
    """Folder holding the split files for one (training culture, held-out topic) run."""
    return SPLITS_DIR / f"train_{train_culture}" / f"holdout_{holdout}"
