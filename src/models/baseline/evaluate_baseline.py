
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report)

from get_paths import (
    SPLITS_DIR,
    BASELINE_DIR,
    BASELINE_EVALUATION_DIR)

from params import ID2LABEL
from models.model_utils import compute_metrics


# =====================================
# Logistic regression evaluation!
# =======================================


# load model
def load_model():
    model = joblib.load(BASELINE_DIR / "logistic_regression.joblib")
    return model


# calculate evaluation metrics
def evaluate_model(model, df, dataset_name):

    # statements
    X = df["statement"].fillna("").astype(str)
    # true labels
    y_true = df["label_id"].astype(int).to_numpy()
    # predictions
    y_pred = model.predict(X).astype(int)

    # calculate metrics
    metrics = compute_metrics((y_pred, y_true), logits=False)
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    metrics["classification_report"] = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[ID2LABEL[0], ID2LABEL[1]],
        output_dict=True,
        zero_division=0)

    # save predictions
    results = df.copy()
    results["predicted_label_id"] = y_pred
    results["predicted_label"] = [ID2LABEL[int(label)] for label in y_pred]

    results.to_csv(BASELINE_EVALUATION_DIR / f"{dataset_name}_predictions.csv", index=False)

    # save metrics
    with open(BASELINE_EVALUATION_DIR / f"{dataset_name}_metrics.json",
        "w") as file:
        json.dump(metrics, file, indent=4)

    print(f"\nPredictions and metrics saved for {dataset_name}.")

    return metrics, results



def main():

    BASELINE_EVALUATION_DIR.mkdir(parents=True,exist_ok=True)

    print("\n" + "=" * 60)
    print("Logistic regression evaluation")
    print("=" * 60)

    # load model
    model = load_model()
    print("\nLogistic Regression model loaded successfully.")

    # Load test datasets
    test_us = pd.read_csv(SPLITS_DIR / "test_us.csv")
    test_india = pd.read_csv(SPLITS_DIR / "heldout_india.csv")

    # evaluate on US and India
    us_metrics, us_predictions = evaluate_model(model, test_us, "EnglishUS_test")
    india_metrics, india_predictions = evaluate_model(model, test_india, "EnglishIndia_heldout")

    print(f"\nResults saved in: {BASELINE_EVALUATION_DIR}")

    return {
        "us_metrics": us_metrics,
        "india_metrics": india_metrics,
        "us_predictions": us_predictions,
        "india_predictions": india_predictions }

if __name__ == "__main__":
    main()
