# Cross-topic and cross-population lie detection with contextual embeddings
 
This project tests whether text-based deception detection built on contextual embeddings
generalises (a) to a **topic the model has never seen** and (b) to a **different population**
(US English speakers vs. Indian English speakers). It compares three ways of using a
ModernBERT-based encoder: frozen embeddings with logistic regression, SetFit, and full
fine-tuning.
 
## Data
 
The data come from the cross-cultural deception corpus introduced in:
 
> Verónica Pérez-Rosas and Rada Mihalcea. 2014. Cross-cultural Deception Detection. In
> *Proceedings of the 52nd Annual Meeting of the Association for Computational Linguistics (Short
> Papers)*, pages 440-445, Baltimore, Maryland. https://aclanthology.org/P14-2072
 
As described in the paper, short truthful and deceptive statements were collected on three topics
(opinions on abortion, opinions on the death penalty, and feelings about a best friend). The English
data were collected on Amazon Mechanical Turk with a location restriction (US and India), with 100
truthful and 100 deceptive statements per topic. Participants first wrote their truthful
statements and then their deceptive ones. 
 
Used here:
 
- 3 topics: abortion, best friend, death penalty
- 2 English populations: `EnglishUS` and `EnglishIndia`
- 200 statements per topic per culture (600 per culture), balanced between truthful and deceptive
- statements average well under 100 words and run up to about 250 words
 
The paper also describes a smaller Spanish (Mexico) dataset; neither it nor the other cultures
listed in `params.py` are used in the current experiments. The paper states that the datasets are
publicly available from its authors' site (nlp.eecs.umich.edu). Place the raw data in
`data/raw_data/crossCulturalDeception.2014/`. The data are not committed to this repository.
 
### Prior results on this corpus
The original paper trained SVM classifiers on unigram and LIWC features with ten-fold
cross-validation, together with a similar leave-one-topic-out approach for cross-topic classification (Pérez-Rosas & Mihalcea, 2014). With unigram features it reports average accuracies of roughly 73% (US) and 54% (India) for cross-topic classification, and roughly 54% to 56% for cross-culture classification between US and India. 

 
## Why leave-one-topic-out?
 
The original plan was to pool the three topics, split the US data randomly into train and test,
and test on India. That design has a problem: in a random split, every topic appears in both
training and test data. A model can then score well by learning topic-specific vocabulary,
opinions, or style that happen to correlate with the label, without learning anything about
deception that would transfer. People talk differently about abortion than about a best friend, so
topic is a potential confound. (The original paper found cross-topic accuracy comparable to
within-topic accuracy for unigram classifiers, so how much topic matters for contextual
embeddings is itself an empirical question.)
 
Leave-one-topic-out (LOTO) removes that shortcut:
 
- Train on two topics, test on the third. The test topic is completely unseen, so performance
  reflects whether the model captured something that carries across topics.
- Repeat with each topic held out, so every topic is the test topic once and no single topic's
  difficulty decides the result.
- Because splits are determined by topic and culture, nothing about them is random, so there is no
  split-seed variance to worry about; only training randomness remains, which is handled with
  multiple seeds.
 
### The two directions and three test conditions
 
Every experiment is run in both directions: train on US and test on India, and train on India and
test on US. For each held-out topic, three test sets are evaluated:
 
| Test set | What it measures |
|---|---|
| `test_topic` | Same population, **new topic** |
| `test_other_culture_full` | **New population**, all topics (includes topics seen in training) |
| `test_other_culture_same_topic` | **New population and new topic** (the hardest case) |
 
Comparing these tells you where generalisation breaks: a drop from the first to the second is a
population effect, a drop from the second to the third is a topic effect on top of it. Running both
directions checks that any gap is not specific to the US data.
 
 
## Models and why they are included
 
All methods use the same encoder family (ModernBERT) and the same splits. 
 
1. **Frozen embeddings + logistic regression (`frozen_lr`).**
   Logistic regression on frozen embeddings, where statements are encoded by a pretrained ModernBERT-based sentence-embedding model (gte-modernbert-base). This is an embedding reference point to test if pretrained embeddings already carry a deception signal.
 
2. **SetFit (`setfit`).**
   Contrastive fine-tuning of the same embedding model on pairs of statements (learning rate: 5e-6, iterations: 20, 16,000 pairs per run, one epoch, batch size: 16), followed by a logistic regression head. 
 
3. **Full fine-tuning (`finetune`).**
   ModernBERT-base with a classification head, fully fine-tuned (learning rate 2e-5, batch size 8, three epochs, weight decay 0.01, maximum length 512). This is the heaviest and most flexible approach, but also the most prone to overfitting and seed variance when working with a smaller dataset.
 
4. **Shortcut baselines (`length_only`, `tfidf_lr`).**
   Logistic regression on word count alone, and on TF-IDF unigrams. 
   They show how much of any result can be explained by length or by vocabulary. 
 
 
**Why compare all three.** If the simple frozen baseline matches the fine-tuned models, the extra
cost is not justified and that is a finding in itself. If only the fine-tuned models generalise,
fine-tuning is adding task-relevant signal. If none generalise beyond chance, the data may not
support cross-topic deception detection at all.
 

## Evaluation
 
- **Metrics:** AUROC (threshold-free) and accuracy.
- **Seeds:** SetFit and fine-tuning are run with 3 seeds by default (training is noisy at this
  size); `frozen_lr` is deterministic and runs once.
- **Pooling:** For `test_topic` and `test_other_culture_same_topic`, predictions are pooled across
  the three held-out topics (the examples do not overlap between runs, so pooling is valid) and a
  95% bootstrap confidence interval is computed by resampling examples. `test_other_culture_full`
  reuses the same other-culture examples in every run, so it is reported per held-out run rather
  than pooled.
 
## Repository structure
 
```
.
├── README.md
├── requirements.txt
├── data/                          not committed
│   ├── raw_data/crossCulturalDeception.2014/
│   ├── cleaned_dataset.csv
│   └── splits/                    
├── results/                       
│   ├── plots/
│   └── topic_holdout/             preds/, tables/, per_run_metrics.csv, pooled_metrics.csv
└── src/
    ├── params.py                  all settings 
    ├── get_paths.py               all paths
    ├── main.py                    runs the whole pipeline in order
    ├── run_experiment.py          loops over runs and methods, saves predictions
    ├── aggregate_results.py       metrics and bootstrap CIs from saved predictions
    ├── make_report.py             plots (dot-and-whisker, heatmaps) and tables (csv)
    ├── prepare/
    │   ├── load_data.py           raw data -> one table
    │   ├── clean_data.py          cleaning -> cleaned_dataset.csv
    │   └── split_data.py          leave-one-topic-out splits
    └── models/                    library code used by run_experiment.py
        ├── bert_trainer.py        BERT setup
        ├── baselines.py           frozen embeddings + LR, length-only, TF-IDF
        ├── setfit_model.py        SetFit
        └── finetune.py            full fine-tuning method
```
 
Data flow: raw data -> cleaned data -> splits -> predictions -> aggregated tables --> plots



 ## Technical Requirements 
The pipeline was run with Python v3.12.3 on UCloud with the VSCode IDE, on a 1/7 gpu-nvidia-b200 machine. 


## Setup
To set up the virtual environment (`env`) and install necessary packages, open a terminal at the repository root and run:  
```bash
bash setup_env.sh
```
In order to run the Jupyter Notebooks, install IPython kernel, by running: 

```bash
bash env_to_jupyter.sh
```
Lastly, activate the environment with:
```bash
source .venv/bin/activate
```
 
 
## Running

To run the full pipeline nagivate to the `src` folder and from within run the main script:   
```bash 
python main.py                       # load, clean, split, run all methods, aggregate, plots, tables
```

 
## Outputs
 
- `results/topic_holdout/preds/` one CSV per (culture, held-out topic, method, seed) with the
  predicted probability of "deceptive" for every example in every test set
- `results/topic_holdout/per_run_metrics.csv` metrics per run, mean and std over seeds
- `results/topic_holdout/pooled_metrics.csv` headline metrics with 95% bootstrap CIs
- `results/topic_holdout/tables/` tables (`.csv`) with AUROC and CIs
- `results/plots/` the dot-and-whisker plot, per-topic heatmaps and score-vs-energy plot
 
## Limitations and notes

 
## Results
 
All numbers are AUROC. Table 1 gives 95% bootstrap confidence intervals, with predictions pooled over the
three held-out topics (about 600 statements per cell; SetFit and fine-tuning are averaged over three seeds
inside every bootstrap resample). Chance is 0.5.
 
**Table 1: pooled over the three held-out topics**
 
| Trained on | Test set | Length only | TF-IDF + LR | Frozen + LR | SetFit | Fine-tuned |
|---|---|---|---|---|---|---|
| US | New topic, same population | 0.646 [0.600, 0.689] | 0.720 [0.680, 0.760] | 0.591 [0.548, 0.638] | 0.695 [0.651, 0.733] | 0.713 [0.677, 0.750] |
| US | New topic + new population | 0.575 [0.531, 0.619] | 0.551 [0.502, 0.597] | 0.537 [0.490, 0.585] | 0.583 [0.539, 0.627] | 0.574 [0.531, 0.616] |
| India | New topic, same population | 0.574 [0.529, 0.617] | 0.564 [0.520, 0.610] | 0.543 [0.496, 0.590] | 0.536 [0.492, 0.584] | 0.573 [0.530, 0.610] |
| India | New topic + new population | 0.658 [0.616, 0.701] | 0.550 [0.506, 0.593] | 0.583 [0.539, 0.628] | 0.550 [0.507, 0.601] | 0.619 [0.578, 0.657] |
 
**Table 2: the other population, all topics, by topic left out of training** (point estimates; the 95%
intervals are about +/- 0.04)
 
| Trained on | Topic left out | Length only | TF-IDF + LR | Frozen + LR | SetFit | Fine-tuned |
|---|---|---|---|---|---|---|
| US | abortion | 0.578 | 0.622 | 0.683 | 0.673 | 0.658 |
| US | bestFriend | 0.579 | 0.558 | 0.571 | 0.572 | 0.579 |
| US | deathPenalty | 0.579 | 0.610 | 0.624 | 0.633 | 0.652 |
| India | abortion | 0.663 | 0.700 | 0.742 | 0.737 | 0.726 |
| India | bestFriend | 0.663 | 0.562 | 0.611 | 0.577 | 0.645 |
| India | deathPenalty | 0.663 | 0.652 | 0.702 | 0.686 | 0.715 |
 
