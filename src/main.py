import pandas as pd

from data.load_data import main as load_data
from data.clean_data import main as clean_dataset
from data.split_data import main as split_data

from models.baseline.train_baseline import main as train_baseline
from models.bert.train_bert import main as train_bert

from models.baseline.evaluate_baseline import main as evaluate_baseline
from models.bert.evaluate_bert import main as evaluate_bert
from models.compare_models import main as compare_models

def main():

    # 1. Load raw data
    print("\n1. Loading raw data...")
    load_data()

    # 2. Clean data
    print("\n2. Cleaning data...")
    clean_dataset()

    # 3. Split data
    print("\n3. Splitting dataset...")
    split_data()

    # 4. Train baseline
    print("\n4. Training baseline...")
    train_baseline()

    # 5. Train BERT (optimization runs only if needed)
    print("\n5. Training BERT...")
    train_bert()

    # 6. Evaluate baseline
    print("\n6. Evaluating baseline...")
    evaluate_baseline()

    # 7. Evaluate BERT
    print("\n7. Evaluating BERT...")
    evaluate_bert()

    # 8. Compare models
    print("\n8. Comparing models...")
    compare_models()

    print("\nPipeline completed!")


if __name__ == "__main__":
    main()