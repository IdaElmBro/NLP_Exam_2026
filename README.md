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
│ 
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

 ## Results
 
Reported in the paper as Tables 3 to 6 and Figures 1 and 2; `make_report.py` writes them to
`results/topic_holdout/tables/` and `results/plots/`. The raw numbers are in `pooled_metrics.csv` and
`per_run_metrics.csv`.
 
| Paper | File |
|---|---|
| Table 3: AUROC [95% CI], pooled over the three held-out topics | `table1_pooled_auroc.csv` |
| Table 4: accuracy [95% CI] at a 0.5 cutoff, same layout | `table2_pooled_accuracy.csv` |
| Table 5: AUROC on all topics of the other population, by topic left out | `table3_other_population_auroc.csv` |
| Table 6: per-method summary (mean AUROC, wins against word count and frozen embeddings, seed variation) | `table4_method_summary.csv` |
| Figure 1: dot plot of Table 1 with the word-count interval as a grey band | `figure1_pooled_auroc.png` |
| Figure 2: mean AUROC per method and held-out topic | `figure2_heatmaps_auroc.png` |

### Main findings:
 
- Performance is modest: pooled AUROC 0.536 to 0.720, accuracy 0.523 to 0.670.
- No method reliably beats a classifier that sees only word count.
- On a new US topic TF-IDF, fine-tuned ModernBERT and SetFit reach AUROC 0.69 to 0.72, against 0.646 for word
  count, but the intervals overlap. On new India topics no method exceeds 0.574.
- Cross-population transfer is weak: US-trained TF-IDF, fine-tuned and SetFit models clearly outperform
  their India-trained counterparts on US data, and every method is near chance (0.54 to 0.58) on India data.
- Adapting the encoder adds little: fine-tuning beats frozen embeddings in 11 of 18 comparisons by 0.009 on
  average, SetFit in 4 of 18.