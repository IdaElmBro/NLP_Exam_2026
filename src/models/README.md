

## src/models/
 
This folder has all the scripts specific to each of the five models. 
 
| Method | Function | File | What it does |
|---|---|---|---|
| `length_only` | `run_length_only` | `baselines.py` | logistic regression on word count alone |
| `tfidf_lr` | `run_tfidf_lr` | `baselines.py` | logistic regression on TF-IDF unigrams |
| `frozen_lr` | `run_frozen_lr` | `baselines.py` | frozen sentence embeddings + logistic regression |
| `setfit` | `run_setfit` | `setfit_model.py` | contrastive fine-tuning of the embedding model + logistic regression head |
| `finetune` | `run_finetune` | `finetune.py` | Fine-tuned ModernBERT with a classification head|
 
`bert_trainer.py` has the setup used by `finetune.py` (tokenizer, tokenised data, Hugging Face Trainer).
 
## Notes
 
- All settings (model names, learning rates, batch sizes, epochs) are in `params.py`.
- No method uses a validation set or tunes anything; training is fixed in advance.
- `length_only`, `tfidf_lr` and `frozen_lr` are deterministic and are run once; `setfit` and `finetune` are run
  with every seed in `params.SEEDS`.
 
