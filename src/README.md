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
statements and then their deceptive ones. The paper also reports that deceptive statements are
shorter on average than truthful ones (about 62 vs. 81 words).
 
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
cross-validation, and also ran the experiments this project builds on: cross-topic classification
(train on two topics, test on the third) and cross-culture classification (US to India and India to
US). With unigram features it reports average accuracies of roughly 73% (US) and 54% (India) for
cross-topic classification, and roughly 54% to 56% for cross-culture classification between US and
India. The authors conclude that the classifiers are not very sensitive to topic. These numbers use
different features, protocols and metrics, so they are context rather than a benchmark. This
project asks whether contextual embeddings change that picture.
 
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
 
### Tuning
 
The experiments use fixed hyperparameters from `params.py` and do no tuning, so no test data can
influence a choice. If you add tuning, it must use only the two training topics (for example train on
one, validate on the other) and never the held-out topic or the other culture. The SetFit learning rate
(5e-6) was set lower than the common 2e-5 after training diverged at the higher value; it was not tuned
on test data.
 
## Methods and why they are included
 
All methods use the same encoder family (ModernBERT) and the same splits, and write predictions in
the same format, so results are directly comparable.
 
1. **Frozen embeddings + logistic regression (`frozen_lr`).**
   Statements are encoded once by a pretrained sentence-embedding model and a linear classifier is
   trained on top. This is the reference point. It has almost no hyperparameters, is deterministic,
   and is hard to beat with 400 training examples. It also answers a separate question: do the
   pretrained representations already carry a deception signal, or does fine-tuning have to create
   it?
 
2. **SetFit (`setfit`).**
   Contrastive fine-tuning of the sentence-embedding model on pairs of statements (same label vs.
   different label), followed by a logistic regression head. SetFit is designed for small labelled
   datasets, which matches the 400 training examples per run. It adapts the embedding space to the
   task without a large number of updates. The risk is that it also adapts to topic cues, which the
   held-out-topic test will show.
 
3. **Full fine-tuning (`finetune`).**
   ModernBERT with a classification head, trained end to end. This is the standard approach and
   the most flexible one, but with a few hundred examples it is the most prone to overfitting and
   to seed-to-seed variance. It is included to see whether the extra flexibility pays off.
 
4. **Shortcut baselines (`length_only`, `tfidf_lr`).**
   Logistic regression on word count alone, and on TF-IDF unigrams. They use no pretrained model, so
   they show how much of any result can be explained by length (the paper reports that deceptive
   statements are shorter) or by vocabulary. A model that does not clearly beat them has not shown
   that it learned more than these shortcuts.
 
**Why ModernBERT.** It is a modern encoder that supports long inputs and performs well on
classification and embedding tasks. (Most statements are short, so long context is a minor factor
here; the longest, up to about 250 words, fit within 512 tokens.) For the frozen and SetFit methods, a ModernBERT-based
*embedding* checkpoint is used rather than the raw masked-language-model checkpoint, because raw
checkpoints are not trained to give meaningful sentence embeddings. Full fine-tuning uses the raw
checkpoint.
 
**Why compare all three.** If the simple frozen baseline matches the fine-tuned models, the extra
cost is not justified and that is a finding in itself. If only the fine-tuned models generalise,
fine-tuning is adding task-relevant signal. If none generalise beyond chance, the data may not
support cross-topic deception detection at all.
 
## Evaluation
 
- **Metrics:** AUROC (threshold-free) and balanced accuracy.
- **Seeds:** SetFit and fine-tuning are run with 3 seeds by default (training is noisy at this
  size); `frozen_lr` is deterministic and runs once.
- **Pooling:** For `test_topic` and `test_other_culture_same_topic`, predictions are pooled across
  the three held-out topics (the examples do not overlap between runs, so pooling is valid) and a
  95% bootstrap confidence interval is computed by resampling examples. `test_other_culture_full`
  reuses the same other-culture examples in every run, so it is reported per held-out run rather
  than pooled.
- **Precision:** with 200 test examples per topic, a 95% interval on accuracy is roughly +/- 7
  points, and +/- 4 with 600. Small differences between methods should not be over-interpreted.
- **Energy:** measured with CodeCarbon in a separate step after the experiment (`measure_energy.py`; the
  experiment code itself does not use it). Each method is trained three times on one split, which gives the
  energy of one training run, and the total for the whole experiment is estimated as that times the number
  of runs. The values are estimates (CPU power is often modelled rather than measured, and other jobs on a
  shared node affect it), and they only describe the experiment if the step runs on the same kind of node.
 
## Repository structure
 
```
.
├── README.md
├── requirements.txt
├── data/                          not committed
│   ├── raw_data/crossCulturalDeception.2014/
│   ├── cleaned_dataset.csv
│   └── splits/                    generated
├── results/                       not committed
│   ├── hf_cache/
│   ├── plots/
│   └── topic_holdout/             preds/, tables/, per_run_metrics.csv, pooled_metrics.csv
└── src/
    ├── params.py                  all settings (design, hyperparameters, display)
    ├── get_paths.py               all paths
    ├── main.py                    runs the whole pipeline in order
    ├── run_experiment.py          loops over runs and methods, saves predictions
    ├── aggregate_results.py       metrics and bootstrap CIs from saved predictions
    ├── measure_energy.py          energy and CO2 per method (CodeCarbon), run after the experiment
    ├── make_report.py             plots (dot-and-whisker, heatmaps, energy) and tables (csv)
    ├── prepare/
    │   ├── load_data.py           raw data -> one table
    │   ├── clean_data.py          cleaning -> cleaned_dataset.csv
    │   └── split_data.py          leave-one-topic-out splits
    └── models/                    library code used by run_experiment.py
        ├── bert_trainer.py        full fine-tuning setup
        ├── baselines.py           frozen embeddings + LR, length-only, TF-IDF
        ├── setfit_model.py        SetFit
        └── finetune.py            full fine-tuning method
```
 
Data flow: raw data -> cleaned data -> splits -> per-example predictions -> aggregated tables.
Predictions are the interface between modelling and analysis, so adding a method only requires a
new function in `models/` and one entry in `METHODS` in `run_experiment.py`.
 
## Setup
 
```
python -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets sentence-transformers setfit scikit-learn pandas scipy codecarbon
```
 
ModernBERT needs `transformers` 4.48 or later. SetFit has at times lagged behind new
`transformers` releases; pin a compatible set of versions in `requirements.txt`.
 
## Running
 
From inside `src/`:
 
```
python main.py                       # load, clean, split, run all methods, aggregate, plots, tables
```
 
Quick check before spending GPU time:
 
```
python -m prepare.split_data
python -c "from run_experiment import main; main(methods=['length_only', 'tfidf_lr', 'frozen_lr'])"
python aggregate_results.py
```
 
Finished runs are skipped, so an interrupted run can be restarted.
 
**Hardware.** `frozen_lr` runs on a CPU. SetFit and full fine-tuning need a GPU (roughly 12 to 16
GB of memory is enough for base-sized models at the default batch sizes). Each method is trained
6 times (2 directions x 3 held-out topics) per seed.
 
## Outputs
 
- `results/topic_holdout/preds/` one CSV per (culture, held-out topic, method, seed) with the
  predicted probability of "deceptive" for every example in every test set
- `results/topic_holdout/per_run_metrics.csv` metrics per run, mean and std over seeds
- `results/topic_holdout/pooled_metrics.csv` headline metrics with 95% bootstrap CIs
- `results/topic_holdout/emissions.csv` energy (kWh), CO2e (kg) and duration of every measured run
  (written by `measure_energy.py`), and `energy_summary.csv` with energy per run and the estimated total
- `results/topic_holdout/tables/` tables (`.csv`) with AUROC and CIs
- `results/plots/` the dot-and-whisker plot, per-topic heatmaps and score-vs-energy plot
 
## Limitations and notes
 
- **Pairing and speaker overlap.** According to the paper, each participant first wrote truthful
  and then deceptive statements, so truthful and deceptive statements likely come from the same
  people. If the data contain no participant identifier, speaker overlap between training and test
  topics cannot be checked or controlled; keep this in mind when interpreting results.
- **Length confound.** The paper reports that deceptive statements are significantly shorter than
  truthful ones. A model can exploit length alone, so a length-only baseline is worth running to
  see how much of any result length explains.
- **Small data.** 400 training and 200 test examples per run give wide confidence intervals and
  noisy fine-tuning; report seed variance and avoid heavy hyperparameter search.
- **Truncation.** Statements are mostly short but run up to about 250 words; 512 tokens covers
  them. Much shorter limits (e.g. 128) would cut off the longest ones.
- **English only.** The current embedding model is English-focused. Extending to the Spanish (Mexico)
  data as a further cross-population test would require a multilingual encoder.
- **Fixed hyperparameters.** Final runs use fixed settings and the last checkpoint, with no model
  selection on test data.
 
## Reference
 
Pérez-Rosas, V. and Mihalcea, R. 2014. Cross-cultural Deception Detection. ACL 2014 (Short
Papers), pp. 440-445. https://aclanthology.org/P14-2072
 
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
 
**Few differences between methods are statistically clear.** Across the ten cells with intervals (the four in
Table 1 and the six in Table 2), a method's interval lies entirely above length-only's in one case: US-trained
frozen embeddings (0.683) and SetFit (0.673) on the India data when abortion is left out, against 0.578 for
length-only. It lies entirely below in two cases, both India-trained: TF-IDF and SetFit under length-only on
the new-topic, new-population test (0.550 against 0.658), and again with bestFriend left out (0.562 and 0.577
against 0.663). Everywhere else the intervals overlap. Overlap is a conservative check, so smaller true
differences may exist.
 
**New topic, same population (US).** TF-IDF (0.720), fine-tuned (0.713) and SetFit (0.695) are 0.05 to 0.07 above
length-only (0.646), but the intervals overlap. Frozen embeddings (0.591) are clearly below those three. That is
partly an effect of pooling: the frozen model's AUROC within each held-out topic is 0.70 to 0.72, but the three
runs are separately trained models whose scores sit on different scales, and pooling their predictions costs
the frozen model 0.12 AUROC (against 0.00 to 0.03 for the other methods).
 
**New population.** US-trained models tested on India, with the topic left out, are weak: every method scores
0.54 to 0.58 and none can be told apart. India-trained models tested on US data do better with all topics
(Table 2), where fine-tuned, frozen and SetFit models reach 0.58 to 0.74 depending on the topic left out.
 
**New India topics are close to chance.** India-trained models on a held-out India topic score 0.54 to 0.57, and
the intervals for frozen embeddings (0.543) and SetFit (0.536) include 0.5. This agrees with the weak India
results reported in the original paper.
 
**Topics.** Abortion is the easiest topic to leave out (0.62 to 0.74 for the four learned methods in Table 2)
and bestFriend the hardest (0.56 to 0.65).
 
**Fine-tuning** is within 0.04 of the best method in every row of Table 1, but it is never clearly separated
from length-only, and its scores vary most across seeds (mean seed standard deviation 0.025, against 0.010
for SetFit). Balanced accuracy at the 0.5 cutoff is lower throughout (0.52 to 0.67 in the cells of Table 1);
on the new US topic, TF-IDF (0.670) and fine-tuned (0.667) are well above frozen embeddings (0.558), with
length-only (0.595) in between.
 
**Interpretation.** The data support a cautious conclusion: contextual embeddings give at most modest and
uncertain gains over a model that sees only word count. The clearest gains are US-trained on a new US topic
(point estimates only) and US-trained on India with abortion left out. In several conditions (new India topics, and
new-topic, new-population for US-trained models) no method is distinguishable from length-only, and in two
cases length-only is clearly better than TF-IDF and SetFit.
 
**Caveats.** Pooled AUROC mixes the predictions of three separately trained models, so it reflects ranking
quality and how comparable the scores are across runs; the per-topic numbers in Table 2 isolate ranking. The
experiments do not yet show whether the embedding scores carry information beyond length (a length-controlled
AUROC and a model on embeddings plus length would test that), and a paired comparison on the same test
statements could detect smaller differences than the overlap check used here. The SetFit learning rate was
lowered from 2e-5 to 5e-6 after training diverged, not tuned on test data; other hyperparameters were fixed.
 