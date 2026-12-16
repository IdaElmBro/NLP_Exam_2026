# Cross-topic and cross-population lie detection with contextual embeddings
 
This project tests whether text-based deception detection built on contextual embeddings
generalises to a **topic the model has never seen** and to a **different population**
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

The raw data also contain a Spanish and Romanian dataset. These are not used in the study.
 
 
### Prior results on this corpus
The original paper trained SVM classifiers on unigram and LIWC features with ten-fold
cross-validation, together with a similar leave-one-topic-out approach for cross-topic classification (Pérez-Rosas & Mihalcea, 2014). With unigram features it reports average accuracies of roughly 73% (US) and 54% (India) for cross-topic classification, and roughly 54% to 56% for cross-culture classification between US and India. 
 
 
## Repository structure
 
```
├── README.md
├── requirements.txt
├── env_to_jupyter.sh
├── setup_env.sh
├── data/                   
├── results/                         
└── src/                    
```
 
Data flow: raw data -> cleaned data -> splits -> predictions -> aggregated tables -> plots



 ## Technical Requirements 
The pipeline was run with Python v3.12.3 on UCloud with the Visual Studio Code IDE, on a 1/7 gpu-nvidia-b200 machine. 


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
 

### Main findings:
 
- Performance is modest: pooled AUROC 0.536 to 0.720, accuracy 0.523 to 0.670.
- No method reliably beats a classifier that sees only word count.
- On a new US topic TF-IDF, fine-tuned ModernBERT and SetFit reach AUROC 0.69 to 0.72, against 0.646 for word
  count, but the intervals overlap. On new India topics no method exceeds 0.574.
- Cross-population transfer is weak: US-trained TF-IDF, fine-tuned and SetFit models clearly outperform
  their India-trained counterparts on US data, and every method is near chance (0.54 to 0.58) on India data.
- Adapting the encoder adds little: fine-tuning beats frozen embeddings in 11 of 18 comparisons by 0.009 on
  average, SetFit in 4 of 18.