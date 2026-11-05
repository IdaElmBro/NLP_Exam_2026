
import pandas as pd

from params import LABEL2ID, CULTURES_ENGLISH
from get_paths import DATASET_PATH, DATA_DIR


def clean_dataset(df):
    """
    Clean the full dataset:
    - Remove missing or empty statements
    - Normalize whitespace
    - Remove one-word statements
    - Remove duplicate statements
    - Map labels to numeric IDs
    """

    df = df.copy()

    # remove missing values
    df = df.dropna(subset=["statement", "label", "culture", "topic"])

    # clean statements
    df["statement"] = (df["statement"].astype(str).str.strip().str.replace(r'^["\']+|["\']+$', '', regex=True).str.replace(r"\s+", " ", regex=True).str.strip())

    # Remove empty statements
    df = df[df["statement"] != ""]

    # Remove one-word statements
    df = df[df["statement"].str.split().str.len() > 1]

    # convert labels to numerical values
    df["label_id"] = df["label"].map(LABEL2ID)

    # remove duplicates
    df = df.drop_duplicates(subset=["culture", "topic", "label", "statement"])

    # save
    df.to_csv(DATA_DIR / "cleaned_dataset.csv", index=False)

    return df.reset_index(drop=True)



def main():
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # load full dataset
    df = pd.read_csv(DATASET_PATH)
    # clean dataset
    df_clean = clean_dataset(df)


if __name__ == "__main__":
    main()
