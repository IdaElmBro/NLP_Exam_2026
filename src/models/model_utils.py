import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score)
from get_paths import SPLITS_DIR


# Load the cross-validation splits or the final training data
def load_data(fold=None):
    """
    Load training and validation data for cross-validation,
    or the full US training dataset for final training.
    """
    # cross-validation
    if fold is not None:
        train_df = pd.read_csv(SPLITS_DIR / f"train_fold_{fold}.csv")
        val_df = pd.read_csv(SPLITS_DIR / f"val_fold_{fold}.csv")
        return train_df, val_df
    # final training
    else:
        train_df = pd.read_csv(SPLITS_DIR / "train_val_us.csv")
        return train_df



def compute_metrics(eval_pred, logits=True):
    """Calculate classification evaluation metrics."""

    predictions, labels = eval_pred

    # make sure it can handle both logits and class predictions for both huggingface and scikit-learn
    if logits:
        predictions = np.argmax(predictions, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0)}