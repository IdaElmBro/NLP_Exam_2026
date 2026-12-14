
"""
Aggregates the saved predictions into result tables with bootstrap CIs.

Outputs (in results/):
  per_run_metrics.csv   AUROC and accuracy per train culture, held-out topic, method, eval set
                        (mean and std over seeds); accuracy uses the 0.5 cutoff
  pooled_metrics.csv    headline numbers with 95% bootstrap CIs:
    - test_topic and test_other_culture_same_topic: pooled over the three held-out topics
      (their examples are disjoint across runs, so pooling is valid)
    - test_other_culture_full: reported per held-out run (the same other-culture examples are
      reused in every run, so pooling would double count them)

The bootstrap resamples examples; each resample is scored for every seed and averaged over seeds,
so the CI reflects test-set sampling noise with seed variance averaged out.

"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from get_paths import PREDICTIONS_DIR, PER_RUN_METRICS_PATH, POOLED_METRICS_PATH
from params import POOLED_EVAL_SETS, FULL_EVAL_SET, N_BOOTSTRAP, BOOTSTRAP_SEED, DECISION_THRESHOLD

rng = np.random.default_rng(BOOTSTRAP_SEED)


def scores(y, P):
    """mean over seeds (columns of P) of AUROC and accuracy"""
    seeds = range(P.shape[1])
    auc = np.mean([roc_auc_score(y, P[:, j]) for j in seeds])
    acc = np.mean([accuracy_score(y, P[:, j] >= DECISION_THRESHOLD) for j in seeds])
    return auc, acc


def bootstrap(group):
    piv = group.pivot(index="key", columns="seed", values="prob")
    y = (group.drop_duplicates("key").set_index("key")
              .loc[piv.index, "label_id"].to_numpy())
    P = piv.to_numpy()
    point = scores(y, P)
    boots = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(scores(y[idx], P[idx]))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    return {"n": len(y), "n_seeds": P.shape[1],
            "auroc": point[0], "auroc_lo": lo[0], "auroc_hi": hi[0],
            "acc": point[1], "acc_lo": lo[1], "acc_hi": hi[1]}


def main():
    files = sorted(PREDICTIONS_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No prediction files in {PREDICTIONS_DIR}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df["key"] = df["holdout"] + "|" + df["eval_set"] + "|" + df["row"].astype(str)

    # ---- per-run metrics (mean/std over seeds) ----
    per_seed = []
    for keys, g in df.groupby(["train_culture", "holdout", "method", "eval_set", "seed"]):
        per_seed.append((*keys,
                         roc_auc_score(g["label_id"], g["prob"]),
                         accuracy_score(g["label_id"], g["prob"] >= DECISION_THRESHOLD)))
    per_seed = pd.DataFrame(per_seed, columns=["train_culture", "holdout", "method",
                                               "eval_set", "seed", "auroc", "acc"])
    per_run = (per_seed.groupby(["train_culture", "holdout", "method", "eval_set"])
                       [["auroc", "acc"]].agg(["mean", "std"]).round(3))
    per_run.to_csv(PER_RUN_METRICS_PATH)
    print("\nPer-run metrics (mean/std over seeds):\n", per_run)

    # ---- pooled / per-run metrics with bootstrap CIs ----
    rows = []
    for keys, g in df[df["eval_set"].isin(POOLED_EVAL_SETS)].groupby(["train_culture", "method", "eval_set"]):
        rows.append({"train_culture": keys[0], "method": keys[1], "eval_set": keys[2],
                     "holdout": "pooled(all 3)", **bootstrap(g)})
    for keys, g in df[df["eval_set"] == FULL_EVAL_SET].groupby(["train_culture", "method", "eval_set", "holdout"]):
        rows.append({"train_culture": keys[0], "method": keys[1], "eval_set": keys[2],
                     "holdout": keys[3], **bootstrap(g)})
    pooled = pd.DataFrame(rows).round(3)
    pooled.to_csv(POOLED_METRICS_PATH, index=False)
    print("\nPooled metrics with 95% bootstrap CIs:\n", pooled.to_string(index=False))


if __name__ == "__main__":
    main()
