
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments)

from get_paths import CACHE_DIR, TMP_DIR
from params import (
    BERT_NAME,
    MAX_LENGTH,          
    RANDOM_SEED,
    LEARNING_RATE,
    TRAIN_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    EPOCHS,
    WEIGHT_DECAY,
    METRIC_FOR_BEST_MODEL,
    LABEL2ID,
    ID2LABEL)
from models.model_utils import compute_metrics


def get_tokenizer():
    return AutoTokenizer.from_pretrained(BERT_NAME, cache_dir=CACHE_DIR)


def tokenize_df(df, tokenizer, text_col="statement"):
    ds = Dataset.from_pandas(
        df[[text_col, "label_id"]].rename(columns={text_col: "statement"}),
        preserve_index=False).rename_column("label_id", "labels")
    return ds.map(
        lambda d: tokenizer(d["statement"], truncation=True, max_length=MAX_LENGTH),
        batched=True)


def prepare_data(train_df, val_df=None, text_col="statement"):
    tokenizer = get_tokenizer()
    train_dataset = tokenize_df(train_df, tokenizer, text_col)
    val_dataset = tokenize_df(val_df, tokenizer, text_col) if val_df is not None else None
    return tokenizer, train_dataset, val_dataset


def create_trainer(tokenizer, train_dataset, val_dataset=None, output_dir=TMP_DIR,
                   seed=RANDOM_SEED, epochs=EPOCHS, learning_rate=LEARNING_RATE,
                   train_batch_size=TRAIN_BATCH_SIZE, weight_decay=WEIGHT_DECAY):
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        cache_dir=CACHE_DIR)

    has_val = val_dataset is not None
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        eval_strategy="epoch" if has_val else "no",
        save_strategy="epoch" if has_val else "no",
        load_best_model_at_end=has_val,
        metric_for_best_model=METRIC_FOR_BEST_MODEL if has_val else None,
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
        seed=seed,
        data_seed=seed)

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics if has_val else None)
