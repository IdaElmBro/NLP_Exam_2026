
import json
import numpy as np
import pandas as pd

from get_paths import (
    BASELINE_EVALUATION_DIR,
    BERT_EVALUATION_DIR,
    PLOT_DIR
)

from models.model_utils import compute_metrics

from params import TOPICS, TOPIC_NAMES

from models.plotting import (
    plot_metrics_comparison,
    plot_confusion_matrices,
    plot_class_f1_comparison
)


# ============================================================
# compare the 2 models
# ============================================================

# load metrics without their prefix 
def load_metrics(path):
    with open(path, "r") as file:
        metrics = json.load(file)

    return {key.removeprefix("eval_").removeprefix("test_"): value
        for key, value in metrics.items()}


def load_predictions(path):
    return pd.read_csv(path)


def load_all_results():

    # metrics
    baseline_us_metrics = load_metrics(BASELINE_EVALUATION_DIR / "EnglishUS_test_metrics.json")
    baseline_india_metrics = load_metrics(BASELINE_EVALUATION_DIR / "EnglishIndia_heldout_metrics.json")

    bert_us_metrics = load_metrics(BERT_EVALUATION_DIR / "EnglishUS_test_metrics.json")

    bert_india_metrics = load_metrics(BERT_EVALUATION_DIR / "EnglishIndia_heldout_metrics.json")

    # predictions
    baseline_us_predictions = load_predictions(BASELINE_EVALUATION_DIR / "EnglishUS_test_predictions.csv")
    baseline_india_predictions = load_predictions(BASELINE_EVALUATION_DIR / "EnglishIndia_heldout_predictions.csv")
    bert_us_predictions = load_predictions(BERT_EVALUATION_DIR / "EnglishUS_test_predictions.csv")
    bert_india_predictions = load_predictions(BERT_EVALUATION_DIR / "EnglishIndia_heldout_predictions.csv")

    return {
        "baseline_us_metrics": baseline_us_metrics,
        "baseline_india_metrics": baseline_india_metrics,
        "bert_us_metrics": bert_us_metrics,
        "bert_india_metrics": bert_india_metrics,

        "baseline_us_predictions": baseline_us_predictions,
        "baseline_india_predictions": baseline_india_predictions,
        "bert_us_predictions": bert_us_predictions,
        "bert_india_predictions": bert_india_predictions}



# create a table with f1 scores per topic
def create_topic_f1_table(baseline_predictions, bert_predictions):

    rows = []

    for topic in TOPICS.values():

        baseline_topic = baseline_predictions[baseline_predictions["topic"] == topic]
        bert_topic = bert_predictions[bert_predictions["topic"] == topic]

        # calculate logreg metrics per topic
        baseline_metrics = compute_metrics((
                baseline_topic["predicted_label_id"].astype(int).to_numpy(),
                baseline_topic["label_id"].astype(int).to_numpy()), logits=False)

        # calculate BERT metrics per topic
        bert_metrics = compute_metrics((
                bert_topic["predicted_label_id"].astype(int).to_numpy(),
                bert_topic["label_id"].astype(int).to_numpy()), logits=False)

        rows.append({
            "Topic": topic,
            "TF-IDF + Logistic Regression": baseline_metrics["f1_macro"],
            "BERT": bert_metrics["f1_macro"]})

    # average F1 across topics
    rows.append({
        "Topic": "Average",
        "TF-IDF + Logistic Regression": np.mean([row["TF-IDF + Logistic Regression"] for row in rows]),
        "BERT": np.mean([row["BERT"] for row in rows])})
    return pd.DataFrame(rows)


# save tables

def save_topic_tables(results):
    
    # English-US test
    us_table = create_topic_f1_table(
        results["baseline_us_predictions"],
        results["bert_us_predictions"])

    # English-India held-out
    india_table = create_topic_f1_table(
        results["baseline_india_predictions"],
        results["bert_india_predictions"])

    # save CSV files
    us_table.to_csv(PLOT_DIR / "topic_f1_english_us.csv", index=False)
    india_table.to_csv(PLOT_DIR / "topic_f1_english_india.csv",index=False)

    print("\nTraining English-US, Test English-US:")
    print(us_table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\nTraining English-US, Test English-India:")
    print(india_table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    return us_table, india_table



def main():

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    results = load_all_results()

    # generate topic-level tables
    us_table, india_table = save_topic_tables(results)

    # overall metrics comparison
    print("\nGenerating overall metrics comparison...")

    plot_metrics_comparison(
        results["baseline_us_metrics"],
        results["baseline_india_metrics"],
        results["bert_us_metrics"],
        results["bert_india_metrics"])

    # confusion matrices
    print("\nGenerating confusion matrices...")

    plot_confusion_matrices(
        results["baseline_us_predictions"],
        results["baseline_india_predictions"],
        results["bert_us_predictions"],
        results["bert_india_predictions"])

    # class-level F1 comparison
    print("\nGenerating class-level F1 comparison...")

    plot_class_f1_comparison(
        results["baseline_us_predictions"],
        results["baseline_india_predictions"],
        results["bert_us_predictions"],
        results["bert_india_predictions"])


    print(f"\nAll comparison results saved in: {PLOT_DIR}")

    return {
        "us_topic_table": us_table,
        "india_topic_table": india_table}


if __name__ == "__main__":
    main()
