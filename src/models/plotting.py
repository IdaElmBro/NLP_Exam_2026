
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.metrics import confusion_matrix, f1_score

from get_paths import PLOT_DIR
from params import ID2LABEL


# --------------------------------------------------
# script with plotting functions for comparing the two models
# --------------------------------------------------

# pverall metrics comparison
def plot_metrics_comparison(baseline_us, baseline_india, bert_us,bert_india):

    metrics = ["accuracy", "precision", "recall", "f1_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "Macro F1"]
    
    datasets = {
        "English-US Test": (baseline_us, bert_us),
        "English-India Held-out": (baseline_india, bert_india)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True )

    for ax, (dataset_name, model_metrics) in zip(
        axes, datasets.items()):

        baseline, bert = model_metrics
        comparison = pd.DataFrame({
            "Logistic Regression": [baseline[m] for m in metrics],
            "BERT": [bert[m] for m in metrics]}, 
            index=metric_labels)

        comparison.plot(kind="bar", ax=ax, width=0.75, ylim=(0, 1))

        ax.set_title(dataset_name)
        ax.set_ylabel("Score")
        ax.set_xlabel("")
        ax.set_xticklabels(metric_labels, rotation=0)
        ax.grid(axis="y",alpha=0.3)
        ax.legend(title="Model")

    fig.suptitle("Overall Model Performance Comparison", fontsize=14)
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "overall_metrics_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()



# confusion matrices comparison

def plot_confusion_matrices(baseline_us_predictions, baseline_india_predictions, bert_us_predictions,bert_india_predictions):

    datasets = [("Logistic Regression - EnglishUS", baseline_us_predictions),
                ("Logistic Regression - EnglishIndia", baseline_india_predictions),
                ("BERT - EnglishUS", bert_us_predictions),
                ("BERT - EnglishIndia", bert_india_predictions)]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    for ax, (title, df) in zip(
        axes.flat, datasets):

        cm = confusion_matrix(df["label_id"], df["predicted_label_id"], labels=[0, 1])

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=[ID2LABEL[0], ID2LABEL[1]],
            yticklabels=[ID2LABEL[0], ID2LABEL[1]], ax=ax)

        ax.set_title(title)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

    fig.suptitle("Confusion Matrices: Model Comparison", fontsize=14)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "confusion_matrices_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


# class-level F1 comparison

def plot_class_f1_comparison(baseline_us_predictions, baseline_india_predictions, bert_us_predictions, bert_india_predictions):

    datasets = {"English-US Test": (baseline_us_predictions, bert_us_predictions),
                "English-India Held-out": (baseline_india_predictions, bert_india_predictions)}

    class_names = [ID2LABEL[0], ID2LABEL[1]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, (dataset_name, predictions) in zip(
        axes, datasets.items()):

        baseline, bert = predictions
        baseline_f1 = f1_score(
            baseline["label_id"],
            baseline["predicted_label_id"],
            labels=[0, 1],
            average=None,
            zero_division=0)

        bert_f1 = f1_score(
            bert["label_id"],
            bert["predicted_label_id"],
            labels=[0, 1],
            average=None,
            zero_division=0)

        comparison = pd.DataFrame({"Logistic Regression": baseline_f1, "BERT": bert_f1}, index=class_names)

        comparison.plot(kind="bar", ax=ax, width=0.7, ylim=(0, 1))

        ax.set_title(dataset_name)
        ax.set_ylabel("F1-score")
        ax.set_xlabel("Class")
        ax.set_xticklabels(
            class_names,
            rotation=0)

        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Model")

    fig.suptitle("F1-score by Class: Model Comparison", fontsize=14)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "class_f1_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


