# src/
 
All code. Run everything from this folder, because the scripts import each other by file name:
 
```
cd src
python main.py
```
 
## Pipeline
 
| Step | File | What it does | Writes |
|---|---|---|---|
| 1 | `prepare/load_data.py` | raw data to one table | `data/crossCulturalDeception2014.csv` |
| 2 | `prepare/clean_data.py` | removes empty, one-word and duplicate statements, maps labels | `data/cleaned_dataset.csv` |
| 3 | `prepare/split_data.py` | leave-one-topic-out splits, both directions | `data/splits/` |
| 4 | `run_experiment.py` | trains every method on every split and predicts the test sets | `results/topic_holdout/preds/` |
| 5 | `aggregate_results.py` | metrics with bootstrap confidence intervals | `per_run_metrics.csv`, `pooled_metrics.csv` |
| 6 | `make_report.py` | plots and tables | `results/plots/`, `results/topic_holdout/tables/` |
 
`main.py` runs steps 1 to 6 in order. Each step also runs alone, for example `python aggregate_results.py`.
Finished runs in step 4 are skipped, so an interrupted run can be started again.
 
## Configuration
 
- `params.py` holds every setting: cultures, topics, seeds, model names, hyperparameters, metrics, and the
  names and colours used in plots. Change settings there, not in the scripts.
- `get_paths.py` holds every path.
 
## Subfolders
 
- `prepare/` data preparation (see `prepare/README.md`)
- `models/` the five models (see `models/README.md`)
- `nbs/` two notebooks with data exploration and a simple error analysis

