
""" Script for loading each raw file from the corpus and make it into one CSV"""

import pandas as pd
import re

from params import TOPICS, CULTURES_ENGLISH, LABELS
from get_paths import DATA_DIR, DATASET_PATH, RAW_DATA_DIR



def load_file(file_path, culture, topic, label):
    """Load statements from the raw files"""

    # empty arrays for storing the ID
    essays = []
    current_id = None
    statement = []

    # open the file
    with file_path.open("r", encoding="utf-8-sig") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue
                
            # find id that matches this format: abortion.False_1 to find the start of each statement
            match = re.match(r"^(\S+)\s+(.+)$", line)
            if match and match.group(1).startswith(topic + "."):

                # save the statement
                if current_id is not None:
                    essays.append({
                        "culture": culture,
                        "topic": topic,
                        "label": label,
                        "statement_id": current_id,
                        "statement": " ".join(statement)
                    })

                current_id = match.group(1)
                statement = [match.group(2)]

            # continue statements if they span more than 1 line 
            elif current_id is not None:
                statement.append(line)

    # save the final statement
    if current_id is not None:
        essays.append({
            "culture": culture,
            "topic": topic,
            "label": label,
            "statement_id": current_id,
            "statement": " ".join(statement)})

    return essays



def load_corpus():
    """Load all EnglishUS and EnglishIndia corpus files."""

    records = []

    # loop through the different folders in the nested raw data and load each files
    for culture in CULTURES_ENGLISH:
        for code, topic in TOPICS.items():
            for raw_label, label in LABELS.items():

                file_path = RAW_DATA_DIR / culture / code / f"{topic}.{raw_label}"

                records.extend(load_file(file_path, culture, topic, label))
    
    # make into a dataframe and save
    df = pd.DataFrame(records)
    df.to_csv(DATASET_PATH, index=False)

    return df




def main():

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = load_corpus()

    # print the distribution of false/true statements
    print(df.groupby(["culture", "topic", "label"]).size())
    
if __name__ == "__main__":
    main()
