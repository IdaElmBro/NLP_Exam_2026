
from prepare.load_data import main as load_data
from prepare.clean_data import main as clean_dataset
from prepare.split_data import main as split_data

from run_experiment import main as run_experiments
from measure_energy import main as measure_energy
from aggregate_results import main as aggregate_results
from make_report import main as make_report


def main():

    print("\n1. Loading raw data...")
    load_data()

    print("\n2. Cleaning data...")
    clean_dataset()

    print("\n3. Splitting dataset (leave-one-topic-out, both directions)...")
    split_data()

    # all five methods, seeds 0 1 2; finished runs are skipped, so this resumes after an interruption
    print("\n4. Running experiments...")
    run_experiments()
    # run_experiments(methods=["length_only", "tfidf_lr", "frozen_lr"])   # quick first look

    # energy of one training run per method (a few minutes); remove this step if you do not need it
    #print("\n5. Measuring energy...")
    #measure_energy()

    print("\n6. Aggregating results...")
    aggregate_results()

    print("\n7. Making plots and tables...")
    make_report()

    print("\nPipeline completed!")


if __name__ == "__main__":
    main()
