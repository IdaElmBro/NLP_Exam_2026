
"""
Trains every method on every leave-one-topic-out split and saves per-example predictions.
Each method is run_x(train_df, evals, seed) -> {eval_set: P(deceptive) per row}.
Finished runs are skipped, so an interrupted run can simply be started again.
(Energy use is measured separately, afterwards, by measure_energy.py.)
"""
import numpy as np
import pandas as pd

from get_paths import SPLITS_DIR, PREDICTIONS_DIR
from params import CULTURES_ENGLISH, SEEDS, EVAL_SETS, DETERMINISTIC_METHODS

from models.baselines import run_frozen_lr, run_length_only, run_tfidf_lr
from models.setfit_model import run_setfit
from models.finetune import run_finetune

METHODS = {"length_only": run_length_only, "tfidf_lr": run_tfidf_lr,
           "frozen_lr": run_frozen_lr, "setfit": run_setfit, "finetune": run_finetune}


def main(methods=None, seeds=None):
    methods = methods or list(METHODS)
    seeds = seeds or SEEDS
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    for culture in CULTURES_ENGLISH:
        for run_dir in sorted((SPLITS_DIR / f"train_{culture}").glob("holdout_*")):
            holdout = run_dir.name.removeprefix("holdout_")
            train_df = pd.read_csv(run_dir / "train_val.csv")
            evals = {name: pd.read_csv(run_dir / f"{name}.csv") for name in EVAL_SETS}

            for method in methods:
                for seed in ([0] if method in DETERMINISTIC_METHODS else seeds):
                    out_file = PREDICTIONS_DIR / f"{culture}__{run_dir.name}__{method}__s{seed}.csv"
                    if out_file.exists():
                        continue
                    print(f"[{culture} | {run_dir.name} | {method} | seed={seed}]")
                    probs = METHODS[method](train_df, evals, seed)

                    pd.concat([pd.DataFrame({
                        "train_culture": culture, "holdout": holdout, "method": method,
                        "seed": seed, "eval_set": name,
                        "row": np.arange(len(df)), "label_id": df["label_id"].to_numpy(),
                        "prob": probs[name]}) for name, df in evals.items()]
                    ).to_csv(out_file, index=False)


if __name__ == "__main__":
    main()
