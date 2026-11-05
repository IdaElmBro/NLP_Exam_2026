import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import Trainer, DataCollatorWithPadding, AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import confusion_matrix, classification_report

from get_paths import SPLITS_DIR, BERT_DIR, BERT_EVALUATION_DIR
from params import MAX_LENGTH, ID2LABEL
from models.model_utils import compute_metrics
from models.bert.bert_model import prepare_data
import json



# Load the saved model and evaluates it on held-out US and India.


# Load test datasets
def load_test_data():

    test_us = pd.read_csv(SPLITS_DIR / "test_us.csv")
    india = pd.read_csv(SPLITS_DIR / "heldout_india.csv")

    return test_us, india


# Evaluate model
def evaluate_model(df, tokenizer, model):

    # tokenize evaluation data
    dataset = Dataset.from_pandas(df[["statement", "label_id"]], preserve_index=False).rename_column("label_id", "labels")

    def tokenize_function(data):
        return tokenizer(data["statement"], truncation=True, max_length=MAX_LENGTH)

    dataset = dataset.map(tokenize_function, batched=True)

    # create evaluation Trainer
    trainer = Trainer(model=model,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics)

    # evaluate and predict
    metrics = trainer.evaluate(dataset)
    predictions = trainer.predict(dataset)
    predicted_labels = np.argmax(predictions.predictions, axis=-1)

    labels = df["label_id"].to_numpy()
    metrics["confusion_matrix"] = confusion_matrix(labels, predicted_labels, labels=[0, 1]).tolist()
    metrics["classification_report"] = classification_report(labels, predicted_labels, labels=[0, 1], target_names=[ID2LABEL[0], ID2LABEL[1]], output_dict=True, zero_division=0)

    # add predictions to dataframe
    result_df = df.copy()
    result_df["predicted_label_id"] = predicted_labels
    result_df["predicted_label"] = result_df["predicted_label_id"].map(ID2LABEL)

    return metrics, result_df


# save results
def save_results(metrics, predictions, dataset_name):

    with open(BERT_EVALUATION_DIR / f"{dataset_name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    predictions.to_csv(BERT_EVALUATION_DIR / f"{dataset_name}_predictions.csv", index=False)


# Main
def main():

    BERT_EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    test_us, india = load_test_data()

    # load saved model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)

    # evaluate US
    us_metrics, us_predictions = evaluate_model(test_us, tokenizer, model)
    save_results(us_metrics, us_predictions, "EnglishUS_test")

    # evaluate India
    india_metrics, india_predictions = evaluate_model(india, tokenizer, model)
    save_results(india_metrics, india_predictions, "EnglishIndia_heldout")

    print("\nBERT evaluation completed!")
    print(f"Results saved in: {BERT_EVALUATION_DIR}")


if __name__ == "__main__":
    main()