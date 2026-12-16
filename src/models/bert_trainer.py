
""" Setup for full fine-tuning: tokenizer, tokenised data and a Hugging Face Trainer """

from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,Trainer, TrainingArguments)
from get_paths import CACHE_DIR, TMP_DIR
from params import (BERT_NAME,MAX_LENGTH, RANDOM_SEED, LEARNING_RATE, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE, EPOCHS, WEIGHT_DECAY, METRIC_FOR_BEST_MODEL, LABEL2ID, ID2LABEL)
from models.model_utils import compute_metrics



def get_tokenizer():
    return AutoTokenizer.from_pretrained(BERT_NAME, cache_dir=CACHE_DIR)


def tokenize_df(df, tokenizer, text_col="statement"):
    """turn a dataframe into a tokenised dataset """
    ds = Dataset.from_pandas(
        df[[text_col, "label_id"]].rename(columns={text_col: "statement"}),
        preserve_index=False).rename_column("label_id", "labels")
    return ds.map(
        lambda d: tokenizer(d["statement"], truncation=True, max_length=MAX_LENGTH),
        batched=True)


def create_trainer(tokenizer, train_dataset, output_dir=TMP_DIR, seed=RANDOM_SEED):
    """ trainer with the fixed settings from params.py"""
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        cache_dir=CACHE_DIR)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=seed,
        data_seed=seed)

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer))      # pads each batch to its longest statement