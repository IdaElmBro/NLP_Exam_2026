#!/bin/bash

# Stop if any command fails
set -e

# Activate virtual environment
source ./env/bin/activate

# Run analysis pipeline

echo -e "\n[1/6] Loading raw data..."
python3 src/01_load_data.py

echo -e "\n[2/6] Cleaning data..."
python3 src/02_clean_data.py

echo -e "\n[3/6] Splitting dataset..."
python3 src/03_split_data.py

echo -e "\n[4/6] Running experiments..."
python3 src/04_run_experiment.py

echo -e "\n[5/6] Aggregating results..."
python3 src/05_aggregate_results.py

echo -e "\n[6/6] Generating plots and tables..."
python3 src/06_make_report.py

# Deactivate environment
deactivate

echo -e "\n Pipeline completed successfully!"