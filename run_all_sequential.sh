#!/bin/bash

# Create directories if they don't exist
mkdir -p results
mkdir -p figures
mkdir -p models
mkdir -p logs

# Run normal experiments
echo "Running normal experiments..."

# ML-100k dataset
echo "Running experiments on ML-100k dataset..."
python run_single_experiment.py normal ML-100k GD
python run_single_experiment.py normal ML-100k SGD
python run_single_experiment.py normal ML-100k ALS
python run_single_experiment.py normal ML-100k GLOCAL-K

# ML-1M dataset
echo "Running experiments on ML-1M dataset..."
python run_single_experiment.py normal ML-1M GD
python run_single_experiment.py normal ML-1M SGD
python run_single_experiment.py normal ML-1M ALS
python run_single_experiment.py normal ML-1M GLOCAL-K

# Run regularization experiments
echo "Running regularization experiments..."

# ML-100k dataset
echo "Running regularization experiments on ML-100k dataset..."
python run_single_experiment.py reg ML-100k GD
python run_single_experiment.py reg ML-100k SGD
python run_single_experiment.py reg ML-100k ALS
python run_single_experiment.py reg ML-100k GLOCAL-K

# ML-1M dataset
echo "Running regularization experiments on ML-1M dataset..."
python run_single_experiment.py reg ML-1M GD
python run_single_experiment.py reg ML-1M SGD
python run_single_experiment.py reg ML-1M ALS
python run_single_experiment.py reg ML-1M GLOCAL-K

# Generate report
echo "Generating report..."
python src/generate_report.py

echo "All experiments completed!"
echo "Report generated at report.md"