# data/ 

 
The data folder contains the csv's: `cleaned_dataset.csv`and the `crossCulturalDeception2014.csv`, and the folders: `raw_data` and `splits`. 

  
### Repository structure: 
```
data/
├──raw_data/crossCulturalDeception.2014/<population>/<topic>/<label> 
├── crossCulturalDeception2014.csv          
├── cleaned_dataset.csv                     
└── splits/                                 
    ├── train_EnglishUS/holdout_<topic>/
    └── train_EnglishIndia/holdout_<topic>/
```
 
## Raw data
 
The cross-cultural deception corpus as desribed in Pérez-Rosas and Mihalcea (2014). The data is divided into seperate folders for truthful and deceptive statements on three topics (abortion, best friend, death penalty), written by American and Indian English speakers
(as well as a Spanish dataset from Mexico, and a Romanian dataset, which is not used here).
The raw data is combined into one table in `crossCulturalDeception2014.csv` (step 1). 
 
## Cleaned data
 
`cleaned_dataset.csv` has one row per statement with the columns `statement`, `label` (truthful or
deceptive), `label_id` (0 or 1), `culture` and `topic`. Cleaning removes missing, empty, one-word and
duplicate statements (step 2).
 
## Splits

### Leave-one-topic-out
 
The pipeline employs a Leave-one-topic-out split: 
 
- Each model is trained on two topics, and tested on the third unseen topic.
- Repeat with each topic held out, so every topic is the test topic once. 

 
Every experiment is run in both directions: train on US and test on India, and train on India and
test on US. For each held-out topic, three test sets are evaluated:
 
| Test set | What it measures |
|---|---|
| `test_topic` | Same population, **new topic** |
| `test_other_culture_full` | **New population**, all topics (includes topics seen in training) |
| `test_other_culture_same_topic` | **New population and new topic** (the hardest case) |
 

This gives 18 comparisons (3 topics x 3 tests  x two directions)

 Each `holdout_<topic>/` folder holds `train_val.csv` and three leave-one-topic-out test sets (step 3).


 