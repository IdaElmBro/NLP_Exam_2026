
import json
import numpy as np
import pandas as pd
import shutil
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from get_paths import (BASELINE_DIR, BASELINE_OUTPUT_DIR, CACHE_DIR, SPLITS_DIR)

from params import (RANDOM_SEED, LABEL2ID, ID2LABEL)

from models.model_utils import (load_data, compute_metrics)



# prepare datasets

def prepare_data(train_df, val_df=None):

    X_train = train_df["statement"].fillna("").astype(str)
    y_train = train_df["label_id"].values

    X_val = None
    y_val = None

    if val_df is not None:
        X_val = val_df["statement"].fillna("").astype(str)
        y_val = val_df["label_id"].values
    return X_train, y_train, X_val, y_val


# create Logistic Regression classifier

def create_classifier():
    # make classifier for logisitic regression + tf-idf
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
                sublinear_tf=True)),

        ("classifier", LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                solver="lbfgs"))])
    return model


# calculate evaluation metrics

def evaluate_model(model, X_val, y_val):
    predictions = model.predict(X_val)
    metrics = compute_metrics((predictions, y_val), logits=False)
    return metrics


# training pipeline for one fold
def train_pipeline(fold):

    # load data
    train_df, val_df = load_data(fold)
    # prepare datasets
    X_train, y_train, X_val, y_val = prepare_data(train_df, val_df)
    # create classifier
    model = create_classifier()
    # train
    model.fit(X_train, y_train)
    # evaluate
    metrics = evaluate_model(model, X_val, y_val)

    print(f"\nFold {fold} results:")
    print(metrics)

    # clean up
    del model
    del train_df, val_df
    del X_train, y_train, X_val, y_val

    return metrics



def main():

    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 5-fold cross-validation
    all_metrics = []

    for fold in range(1, 6):
        print(f"\n{'='*40}")
        print(f"Training fold {fold}/5")
        print(f"{'='*40}")

        metrics = train_pipeline(fold)
        all_metrics.append({"fold": fold, **metrics})

    # save CV results
    results_df = pd.DataFrame(all_metrics)
    results_df.to_csv(BASELINE_DIR / "cv_results.csv", index=False)
    
    print("\nCV results...")
    print(results_df)


    # final training on all US training data
    print("\nTraining final Logistic Regression model...")
    train_df = load_data()
    X_train, y_train, _, _ = prepare_data(train_df)

    model = create_classifier()
    model.fit(X_train, y_train)

    # save final model
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, BASELINE_DIR / "logistic_regression.joblib")
    print("\nFinal model saved!")
    print(f"Location: {BASELINE_DIR}")


if __name__ == "__main__":
    main()
