"""Full fine-tuning model: ModernBERT with a classification head """

from scipy.special import softmax
from models.bert_trainer import get_tokenizer, tokenize_df, create_trainer

# full finetune model

def run_finetune(train_df, evals, seed):
    """Full fine-tuning with a classification head (settings from params.py)."""
    tokenizer = get_tokenizer()
    trainer = create_trainer(tokenizer, tokenize_df(train_df, tokenizer), seed=seed)
    trainer.train()

    return {name: softmax(trainer.predict(tokenize_df(df, tokenizer)).predictions, axis=1)[:, 1]
            for name, df in evals.items()}
