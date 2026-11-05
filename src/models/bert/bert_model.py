import pandas as pd

from datasets import Dataset

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments)

from get_paths import CACHE_DIR

from params import (
    BERT_NAME,
    MAX_LENGTH,
    RANDOM_SEED,
    LEARNING_RATE,
    TRAIN_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    EPOCHS,
    WEIGHT_DECAY,
    LABEL2ID,
    ID2LABEL)

from models.model_utils import compute_metrics



# --------------------------------------------------
# Functions for preparing data and creating trainer
# --------------------------------------------------

# prepare datasets
def prepare_data(train_df, val_df=None, text_col = "statement"):

    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME, cache_dir=CACHE_DIR)

    def tokenize_function(data, text_col = "statement"):
        """Tokenize input data"""
        return tokenizer(data[text_col], truncation=True)

    # for train
    train_dataset = Dataset.from_pandas(train_df[["statement", "label_id"]], preserve_index=False).rename_column("label_id", "labels")
    train_dataset = train_dataset.map(tokenize_function,batched=True)

    # for validation
    val_dataset = None
    if val_df is not None:
        val_dataset = Dataset.from_pandas(val_df[["statement", "label_id"]], preserve_index=False).rename_column("label_id", "labels")
        val_dataset = val_dataset.map(tokenize_function, batched=True)

    return tokenizer, train_dataset, val_dataset



# create Trainer
def create_trainer(tokenizer, train_dataset, val_dataset=None, output_dir=None, epochs=EPOCHS, learning_rate=LEARNING_RATE, train_batch_size=TRAIN_BATCH_SIZE, weight_decay=WEIGHT_DECAY):
    """
    Make trainer function that takes hyperparameters as arguments, so Optuna can use it for optimization. 
    Make it work for both training and validation. 
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        cache_dir=CACHE_DIR)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        eval_strategy="epoch" if val_dataset is not None else "no",
        save_strategy="epoch" if val_dataset is not None else "no",
        load_best_model_at_end=val_dataset is not None,
        metric_for_best_model="f1_macro" if val_dataset is not None else None,
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
        seed=RANDOM_SEED,
        data_seed=RANDOM_SEED)

    # fine-tune
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics if val_dataset is not None else None)
    return trainer