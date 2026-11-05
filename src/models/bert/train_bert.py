from transformers import set_seed

from get_paths import BERT_DIR, CACHE_DIR

from params import RANDOM_SEED
import json

from models.model_utils import load_data
from models.bert.bert_model import prepare_data, create_trainer
from models.bert.bert_optimization import optimize_hyperparameters


# --------------------------------------------------
# Final BERT training
# --------------------------------------------------

def train_final_model(best_params):

    set_seed(RANDOM_SEED)

    # load all US training data and tokenize
    train_df = load_data()
    tokenizer, train_dataset, _ = prepare_data(train_df)

    # Create Trainer using best hyperparameters
    trainer = create_trainer(tokenizer, train_dataset, output_dir=BERT_DIR,
        epochs=best_params["epochs"],
        learning_rate=best_params["learning_rate"],
        train_batch_size=best_params["train_batch_size"],
        weight_decay=best_params["weight_decay"])

    # fine-tune BERT
    trainer.train()

    # save final model and tokenizer
    trainer.save_model(str(BERT_DIR))
    tokenizer.save_pretrained(str(BERT_DIR))

    print("\nFinal BERT model saved!")
    print(f"Location: {BERT_DIR}")




def main():
    BERT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    best_params_path = BERT_DIR / "best_params.json"

    # check if hyperparameter optimization has already been performed
    if best_params_path.exists():
        print("\nLoading previously optimized hyperparameters...")

        with open(best_params_path, "r") as f:
            best_params = json.load(f)

    else:
        print("\nRunning hyperparameter optimization...")
        best_params = optimize_hyperparameters()

    # train final model
    train_final_model(best_params)


if __name__ == "__main__":
    main()