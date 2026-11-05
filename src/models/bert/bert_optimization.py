import json
import numpy as np
import pandas as pd
import torch
import shutil
import optuna

from transformers import set_seed

from get_paths import BERT_DIR, CACHE_DIR

from params import RANDOM_SEED

from models.model_utils import load_data
from models.bert.bert_model import prepare_data, create_trainer


# --------------------------------------------------
# Functions for doing bayesian hyperparameter optimization
# --------------------------------------------------


def train_pipeline(fold, trial_params, trial_number):

    set_seed(RANDOM_SEED)
    
    # load data and prepare
    train_df, val_df = load_data(fold)
    tokenizer, train_dataset, val_dataset = prepare_data(train_df, val_df)
    
    # fine-tune model
    fold_dir = (BERT_DIR / "optuna_checkpoints"/ f"trial_{trial_number}" / f"fold_{fold}")
    try:    
        trainer = create_trainer(tokenizer, train_dataset, val_dataset, output_dir=fold_dir,
                epochs=trial_params["epochs"],
                learning_rate=trial_params["learning_rate"],
                train_batch_size=trial_params["train_batch_size"],
                weight_decay=trial_params["weight_decay"])

        # train and evaluate
        trainer.train()
        metrics = trainer.evaluate()
        return metrics

    # clean up after the fold
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(fold_dir, ignore_errors=True)



# optuna objective function for hyperparameter tuning
def objective(trial):

    # possible hyperparameters
    trial_params = {"learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
        "train_batch_size": trial.suggest_categorical("train_batch_size", [8, 16, 32]),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.3),
        "epochs": trial.suggest_int("epochs", 2, 5)}

    fold_scores = []

    # Run 5-fold cross-validation
    for fold in range(1, 6):
        print(f"\nTrial {trial.number + 1}, fold {fold}/5")
        metrics = train_pipeline(fold, trial_params, trial.number)
        fold_scores.append(metrics["eval_f1_macro"])

    mean_f1 = np.mean(fold_scores)
    print(f"\nTrial {trial.number + 1} mean F1: {mean_f1:.4f}")
    return mean_f1



# bayesian hyperparameter optimization
def optimize_hyperparameters():

    # create Optuna study and run optimization
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective,n_trials=10)

    # best hyperparameters
    best_params = study.best_params
    print("\nBest hyperparameters:")
    print(best_params)

    print(f"\nBest mean CV F1: {study.best_value:.4f}")

    # save all trial results
    results_df = study.trials_dataframe()
    results_df.to_csv(BERT_DIR / "optuna_results.csv", index=False)

    # save best hyperparameters
    with open(BERT_DIR / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=4)
    return best_params


if __name__ == "__main__":
    optimize_hyperparameters()
    