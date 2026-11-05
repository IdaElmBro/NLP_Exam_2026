import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold

from get_paths import SPLITS_DIR, DATA_DIR
from params import RANDOM_SEED, TEST_SIZE



def US_India_split(df):
    """
    separate the cleaned dataset into EnglishUS and EnglishIndia.
    """
    df_us = df[df["culture"] == "EnglishUS"].copy()
    df_india = df[df["culture"] == "EnglishIndia"].copy()

    return df_us.reset_index(drop=True), df_india.reset_index(drop=True)



def create_train_test_split(df):

    # separate US and India
    df_us, df_india = US_India_split(df)

    # we want to stratify by both label and topic
    df_us["stratify_group"] = (df_us["label_id"].astype(str) + "_" +df_us["topic"].astype(str))

    # independent test set 
    train_val, test = train_test_split(df_us,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df_us["stratify_group"])

    # save 
    train_val.to_csv(SPLITS_DIR / "train_val_us.csv", index=False)
    test.to_csv(SPLITS_DIR / "test_us.csv", index=False)
    df_india.to_csv(SPLITS_DIR / "heldout_india.csv", index=False)

    print("Test set:", len(test))
    print("EnglishIndia held-out:", len(df_india))

    return train_val, test, df_india



def create_cv_folds(train_val):
    # make 5-fold cross-validation from the training + val, while keeping the test unseen
    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED)

    # Generate and save folds
    for fold, (train_idx, val_idx) in enumerate(
        skf.split(train_val, train_val["stratify_group"])
    ):
        train = train_val.iloc[train_idx].copy()
        val = train_val.iloc[val_idx].copy()

        # save each fold
        train.to_csv(SPLITS_DIR / f"train_fold_{fold + 1}.csv", index=False)
        val.to_csv(SPLITS_DIR / f"val_fold_{fold + 1}.csv", index=False)

        print(f"\nFold {fold + 1}")
        print(f"Training samples: {len(train)}")
        print(f"Validation samples: {len(val)}")

    print("\nCross-validation folds created!")



def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "cleaned_dataset.csv")
    train_val, test, df_india = create_train_test_split(df)
    create_cv_folds(train_val)
    print("\nData splitting completed!")


if __name__ == "__main__":
    main()