# src/
 
This folder holds all the code. Runs via the root: 
 
```
bash run.sh
```
 
## Pipeline
 
| Step | File | What it does | Writes |
|---|---|---|---|
| 1 | `01_load_data.py` | raw data to one table | `data/crossCulturalDeception2014.csv` |
| 2 | `02_clean_data.py` | removes empty, one-word and duplicate statements, maps labels | `data/cleaned_dataset.csv` |
| 3 | `03_split_data.py` | leave-one-topic-out splits, both directions | `data/splits/` |
| 4 | `04_run_experiment.py` | trains every method on every split and predicts the test sets | `results/topic_holdout/preds/` |
| 5 | `05_aggregate_results.py` | metrics with bootstrap confidence intervals | `per_run_metrics.csv`, `pooled_metrics.csv` |
| 6 | `06_make_report.py` | plots and tables | `results/plots/`, `results/topic_holdout/tables/` |
 
`run.sh` runs steps 1 to 6 in order. 
Finished runs in step 4 are skipped, so an interrupted run can be started again.

## 03_split_data.py
 
For every training population (US, India) and every held-out topic, `03_split_data.py` writes one folder
`data/splits/train_<culture>/holdout_<topic>/` with four files. With 200 statements per topic and culture:
 
| File | Content | Statements |
|---|---|---|
| `train_val.csv` | the two other topics, training population (the training data) | 400 |
| `test_topic.csv` | the held-out topic, training population (new topic, same population) | 200 |
| `test_other_culture_same_topic.csv` | the held-out topic, other population (new topic and new population) | 200 |
| `test_other_culture_full.csv` | all topics, other population (new population) | 600 |
 
## Configuration
 
- `params.py` holds every setting: cultures, topics, seeds, model names, hyperparameters, metrics, and the
  names and colours used in plots. Change settings there, not in the scripts.
- `get_paths.py` holds every path.
 
## Subfolders
 
- `models/` the five models (see `models/README.md`)
- `nbs/` two notebooks with data exploration and a simple error analysis

