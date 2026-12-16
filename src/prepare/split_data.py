"""
Leave-one-topic-out splits, in both directions (train US -> test India, train India -> test US).

For every training population and held-out topic, writes to data/splits/train_<population>/holdout_<topic>/:
  train_val.csv                       the two other topics, training population (the training data)
  test_topic.csv                      the held-out topic, training population (new topic, same population)
  test_other_culture_same_topic.csv   the held-out topic, other population (new topic + new population)
  test_other_culture_full.csv         all topics, other population (new population)
"""

import pandas as pd
from get_paths import SPLITS_DIR, CLEANED_DATASET_PATH, get_run_dir
from params import CULTURES_ENGLISH


def main():
    df = pd.read_csv(CLEANED_DATASET_PATH)

    # loop through the two populations and split
    for train_culture in CULTURES_ENGLISH:
        test_culture = [c for c in CULTURES_ENGLISH if c != train_culture][0]
        train_pop = df[df["culture"] == train_culture]
        test_pop = df[df["culture"] == test_culture]

        # make test and train for each topic
        for held_out in sorted(df["topic"].unique()):
            run_dir = get_run_dir(train_culture, held_out)
            run_dir.mkdir(parents=True, exist_ok=True)

            train_val = train_pop[train_pop["topic"] != held_out]
            train_val.to_csv(run_dir / "train_val.csv", index=False)
            train_pop[train_pop["topic"] == held_out].to_csv(run_dir / "test_topic.csv", index=False)
            test_pop.to_csv(run_dir / "test_other_culture_full.csv", index=False)
            test_pop[test_pop["topic"] == held_out].to_csv(run_dir / "test_other_culture_same_topic.csv", index=False)

    print("Splits created in", SPLITS_DIR)


if __name__ == "__main__":
    main()
