# results/

The results folder contain the folders `topic_holdout` and `plots`. Within `topic_holdout` there's the subfolders: `preds` and `tables` together with the files: `per_run_metrics.csv`and `pooled_metrics.csv`.    

### Repository structure
```
results/
├── topic_holdout/
│   ├── preds/                  
│   ├── per_run_metrics.csv     
│   ├── pooled_metrics.csv      
│   └── tables/               
├── plots/                    
├── hf_cache/                  
```
 
## Predictions (`preds/`)
 
File name: `<culture>__holdout_<topic>__<method>__s<seed>.csv`. One row per test statement with the columns
`train_culture`, `holdout`, `method`, `seed`, `eval_set`, `row` (position in the test file), `label_id` and
`prob` (probability of "deceptive"). Every later step reads only these files.
 
## Metrics
 
- `per_run_metrics.csv`: AUROC and accuracy for every run, with mean and std over seeds.
- `pooled_metrics.csv`: AUROC and accuracy with 95% bootstrap intervals. The two new-topic test sets are pooled
  over the three held-out topics; the all-topics test set is reported per held-out topic.
 
## Tables and figures
 
| Name | Content |
|---|---|
| `table1_pooled_auroc.csv` | AUROC [95% CI], pooled over the three held-out topics |
| `table2_pooled_accuracy.csv` | accuracy [95% CI], same layout |
| `table3_other_population_auroc.csv` | AUROC on all topics of the other population, by topic left out |
| `table4_method_summary.csv` | per method: mean AUROC, wins and mean difference against word count and frozen embeddings, seed variation |
| `figure1_pooled_auroc.png` | dot plot of table 1; the grey band is the word-count interval |
| `figure2_heatmaps_auroc.png` | mean AUROC per method and held-out topic |
 
The tables and figures are written by `src/make_report.py`. Set `METRIC = "acc"` in `src/params.py` to draw
the figures for accuracy instead.
 