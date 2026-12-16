"""
Script for making all the tables and plots from the aggregated results

Outputs: 
Plots (results/plots/):
  figure1_pooled_<metric>.png    forest plot, 95% bootstrap CIs, pooled over the three held-out
                                 topics. grey band = length only, square = TF-IDF, circles = embedding models
  figure2_heatmaps_<metric>.png  heatmap of mean score per model x held-out topic 

Tables (results/topic_holdout/tables/):
  table1_pooled_auroc.csv           AUROC pooled over the three held-out topics
  table2_pooled_accuracy.csv        accuracy pooled over the three held-out topics
  table3_other_population_auroc.csv AUROC on all topics of the other population, per topic left out of training
  table4_method_summary.csv         Summary of model comparison
"""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter

from get_paths import PLOT_DIR, TABLE_DIR, PER_RUN_METRICS_PATH, POOLED_METRICS_PATH, EMISSIONS_PATH
from params import (CULTURES_ENGLISH, METRIC, METRIC_NAMES, EVAL_SETS, POOLED_EVAL_SETS, FULL_EVAL_SET, EVAL_SET_LABELS, METHOD_ORDER,
                    METHOD_NAMES, METHOD_COLORS, BASELINE_METHODS, REFERENCE_METHOD, ADAPTATION_REFERENCE)




# sort the models
def ordered(methods):
    methods = set(methods)
    return [m for m in METHOD_ORDER if m in methods] + sorted(methods - set(METHOD_ORDER))


# draw baselines as squares, the other as circles.
def marker(method):
    return "s" if method in BASELINE_METHODS else "o"

# forrest plot with pooled scores
def forest_plot():
    """Figure 1: pooled score with 95% interval per model"""
    pooled = pd.read_csv(POOLED_METRICS_PATH)
    methods = [m for m in ordered(pooled["method"]) if m != REFERENCE_METHOD] # the reference is the grey band
    cultures = sorted(pooled["train_culture"].unique())
    fig, axes = plt.subplots(1, len(cultures), figsize=(12, 4.5), sharex=True, sharey=True, squeeze=False)

    def row(culture, cond, method):
        r = pooled[(pooled["train_culture"] == culture) & (pooled["eval_set"] == cond) & (pooled["method"] == method)]
        return r.iloc[0] if len(r) else None

    for ax, culture in zip(axes[0], cultures):
        for g, cond in enumerate(POOLED_EVAL_SETS):
            ref = row(culture, cond, REFERENCE_METHOD)
            if ref is not None:                                                  # reference band: its 95% CI
                ax.fill_betweenx([g - 0.42, g + 0.42], ref[f"{METRIC}_lo"], ref[f"{METRIC}_hi"],
                                 color="#BBBBBB", alpha=0.4, zorder=0, linewidth=0)
                ax.plot([ref[METRIC]] * 2, [g - 0.42, g + 0.42], color="#7F7F7F", linewidth=1.5, zorder=1)
            for i, method in enumerate(methods):
                r = row(culture, cond, method)
                if r is None:
                    continue
                y = g + (i - (len(methods) - 1) / 2) * 0.17
                color = METHOD_COLORS.get(method, "black")
                ax.errorbar(r[METRIC], y, xerr=[[r[METRIC] - r[f"{METRIC}_lo"]], [r[f"{METRIC}_hi"] - r[METRIC]]],
                            fmt=marker(method), color=color, capsize=3, markersize=6, zorder=2)
                ax.text(r[f"{METRIC}_hi"] + 0.012, y, f"{r[METRIC]:.2f}", va="center", fontsize=8, color=color)
        ax.axvline(0.5, linestyle="--", color="gray", linewidth=1)              # chance
        ax.set_yticks(range(len(POOLED_EVAL_SETS)))
        ax.set_yticklabels([textwrap.fill(EVAL_SET_LABELS[c], 16) for c in POOLED_EVAL_SETS])
        ax.set_title(f"Trained on {culture}")
        ax.set_xlabel(f"{METRIC_NAMES[METRIC]}  (95% bootstrap CI)")
        ax.grid(axis="y", visible=False)

    axes[0, 0].invert_yaxis()                                                   # shared axis: first condition on top
    axes[0, 0].set_xlim(min(pooled[f"{METRIC}_lo"].min() - 0.04, 0.45), pooled[f"{METRIC}_hi"].max() + 0.08)
    handles = [Patch(facecolor="#BBBBBB", alpha=0.6, label=f"{METHOD_NAMES.get(REFERENCE_METHOD, REFERENCE_METHOD)} (95% CI)")]
    handles += [Line2D([], [], marker=marker(m), linestyle="", color=METHOD_COLORS.get(m, "black"),
                       label=METHOD_NAMES.get(m, m)) for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle("Pooled over the three held-out topics; dashed line = chance", fontsize=10, y=0.98)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(PLOT_DIR / f"figure1_pooled_{METRIC}.png", dpi=200)
    plt.close(fig)

#heatmaps
def heatmaps():
    """Figure 2: mean score per method and held-out topic"""
    per_run = pd.read_csv(PER_RUN_METRICS_PATH, header=[0, 1], index_col=[0, 1, 2, 3])
    data = per_run[(METRIC, "mean")].rename("value").reset_index()
    methods = ordered(data["method"])
    cultures = sorted(data["train_culture"].unique())
    norm = TwoSlopeNorm(vmin=0.3, vcenter=0.5, vmax=0.8)

    fig, axes = plt.subplots(len(cultures), len(EVAL_SETS), squeeze=False, layout="constrained",
                             figsize=(13, 2.2 * len(cultures) + 1))
    for i, culture in enumerate(cultures):
        for j, eval_set in enumerate(EVAL_SETS):
            ax = axes[i, j]
            sub = data[(data["train_culture"] == culture) & (data["eval_set"] == eval_set)]
            grid = sub.pivot(index="method", columns="holdout", values="value").reindex(methods)
            im = ax.imshow(grid.to_numpy(dtype=float), cmap="RdBu", norm=norm, aspect="auto")
            for (r, c), v in np.ndenumerate(grid.to_numpy(dtype=float)):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if (v < 0.38 or v > 0.72) else "black")
            ax.set_xticks(range(grid.shape[1]), grid.columns, fontsize=9)
            ax.set_yticks(range(len(methods)), [METHOD_NAMES.get(m, m) for m in methods] if j == 0 else [])
            ax.grid(False)
            if i == 0:
                ax.set_title(EVAL_SET_LABELS[eval_set], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"Trained on\n{culture}")
    fig.colorbar(im, ax=axes, shrink=0.8, label=f"{METRIC_NAMES[METRIC]} (0.5 = chance)")
    fig.supxlabel("Topic left out of training", fontsize=10)
    fig.savefig(PLOT_DIR / f"figure2_heatmaps_{METRIC}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def pivot(df, index, metric):
    """One row per `index`, one column per model, cells like '0.713 [0.677, 0.750]'."""
    cell = (df[metric].map("{:.3f}".format) + " [" + df[f"{metric}_lo"].map("{:.3f}".format)
            + ", " + df[f"{metric}_hi"].map("{:.3f}".format) + "]")
    df = df.assign(cell=cell, train_culture=pd.Categorical(df["train_culture"], CULTURES_ENGLISH, ordered=True))
    table = df.pivot(index=index, columns="method", values="cell")                  # rows: US before India
    return table[ordered(table.columns)].rename(columns=METHOD_NAMES)


# make a table that summarizes the differences between the models
def method_summary():
    """Table 6: Per model, over the 18 per-topic cells (2 populations x 3 held-out topics x 3 test sets)."""
    per_run = pd.read_csv(PER_RUN_METRICS_PATH, header=[0, 1], index_col=[0, 1, 2, 3])
    auc = per_run[("auroc", "mean")].unstack("method")           # one row per cell, one column per method
    seed_std = per_run[("auroc", "std")].unstack("method")
    rows = {}
    for method in ordered(auc.columns):
        row = {"mean_auroc": round(auc[method].mean(), 3)}
        for ref in (REFERENCE_METHOD, ADAPTATION_REFERENCE):
            if ref in auc.columns and ref != method:
                diff = auc[method] - auc[ref]
                row[f"mean_diff_vs_{ref}"] = round(diff.mean(), 3)
                row[f"wins_vs_{ref}"] = f"{(diff > 0).sum()}/{len(diff)}"
        row["mean_seed_std"] = round(seed_std[method].mean(), 3)
        rows[METHOD_NAMES.get(method, method)] = row
    columns = ["mean_auroc", f"mean_diff_vs_{REFERENCE_METHOD}", f"wins_vs_{REFERENCE_METHOD}",
               f"mean_diff_vs_{ADAPTATION_REFERENCE}", f"wins_vs_{ADAPTATION_REFERENCE}", "mean_seed_std"]
    pd.DataFrame(rows).T[columns].to_csv(TABLE_DIR / "table4_method_summary.csv", index_label="Method")


# tables saved in resutls folder
def make_tables():
    """Tables 1 to 4 as csv files."""
    pooled = pd.read_csv(POOLED_METRICS_PATH)
    labels = [EVAL_SET_LABELS[e] for e in POOLED_EVAL_SETS]
    new_topic = pooled[pooled["eval_set"].isin(POOLED_EVAL_SETS)].assign(
        eval_set=lambda d: pd.Categorical(d["eval_set"].map(EVAL_SET_LABELS), labels, ordered=True))
    full = pooled[pooled["eval_set"] == FULL_EVAL_SET]
    pivot(new_topic, ["train_culture", "eval_set"], "auroc").to_csv(TABLE_DIR / "table1_pooled_auroc.csv")
    pivot(new_topic, ["train_culture", "eval_set"], "acc").to_csv(TABLE_DIR / "table2_pooled_accuracy.csv")
    pivot(full, ["train_culture", "holdout"], "auroc").to_csv(TABLE_DIR / "table3_other_population_auroc.csv")
    method_summary()


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    forest_plot()
    heatmaps()
    make_tables()
    print("Saved plots to", PLOT_DIR, "and tables to", TABLE_DIR)


if __name__ == "__main__":
    main()
