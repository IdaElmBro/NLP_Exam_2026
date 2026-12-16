"""SetFit model: contrastive fine-tuning of the embedding model, then a logistic regression head."""

from datasets import Dataset
from setfit import SetFitModel, Trainer, TrainingArguments

from params import EMBED_MODEL, EMBED_MAX_SEQ_LEN, SETFIT_ARGS

# setfit

def run_setfit(train_df, evals, seed):
    """contrastive fine-tuning of the embedding model + logistic regression head = setfit"""
    train_ds = Dataset.from_pandas(
        train_df[["statement", "label_id"]].rename(columns={"statement": "text", "label_id": "label"}),
        preserve_index=False)

    model = SetFitModel.from_pretrained(EMBED_MODEL)
    model.model_body.max_seq_length = EMBED_MAX_SEQ_LEN
    model.model_body.float() # avoid numerical instability issues

    Trainer(model=model, args=TrainingArguments(seed=seed, **SETFIT_ARGS), train_dataset=train_ds).train()

    return {name: model.predict_proba(df["statement"].tolist(), as_numpy=True)[:, 1]
            for name, df in evals.items()}
