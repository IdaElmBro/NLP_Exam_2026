# src/prepare/
 
This folder has the scripts relevant for data preparation. 
 
| File | What it does |
|---|---|
| `load_data.py` | reads the raw  files and writes them as one table (`data/crossCulturalDeception2014.csv`) |
| `clean_data.py` | removes missing, empty, one-word and duplicate statements, normalises whitespace and quotes, maps labels to numbers (truthful 0, deceptive 1), writes `data/cleaned_dataset.csv` |
| `split_data.py` | creates the leave-one-topic-out splits in `data/splits/` |
 
Each file has a `main()` and is called by `main.py`; `split_data.py` can also be run alone:
`python -m prepare.split_data` from `src/`.
 
## split_data.py
 
For every training population (US, India) and every held-out topic, `split_data.py` writes one folder
`data/splits/train_<culture>/holdout_<topic>/` with four files. With 200 statements per topic and culture:
 
| File | Content | Statements |
|---|---|---|
| `train_val.csv` | the two other topics, training population (the training data) | 400 |
| `test_topic.csv` | the held-out topic, training population (new topic, same population) | 200 |
| `test_other_culture_same_topic.csv` | the held-out topic, other population (new topic and new population) | 200 |
| `test_other_culture_full.csv` | all topics, other population (new population) | 600 |
 