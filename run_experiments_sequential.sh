#!/bin/bash

# Create directories if they don't exist
mkdir -p results
mkdir -p figures
mkdir -p models
mkdir -p logs

# Function to run experiment and log output
run_experiment() {
    exp_type=$1
    dataset=$2
    model=$3
    log_file="logs/${exp_type}_${dataset}_${model}.log"
    
    echo "Running ${exp_type} experiment for ${model} on ${dataset}..."
    echo "Log file: ${log_file}"
    
    # Run experiment and log output
    python run_single_experiment.py ${exp_type} ${dataset} ${model} > ${log_file} 2>&1
    
    # Check if experiment was successful
    if [ $? -eq 0 ]; then
        echo "✅ ${exp_type} experiment for ${model} on ${dataset} completed successfully."
    else
        echo "❌ ${exp_type} experiment for ${model} on ${dataset} failed. Check ${log_file} for details."
    fi
}

# Ask which experiments to run
echo "Which experiments do you want to run?"
echo "1. All experiments (will take a long time)"
echo "2. SGD on ML-100k only"
echo "3. ALS on ML-100k only"
echo "4. GLOCAL-K on ML-100k only"
echo "5. GD on ML-100k only"
echo "6. Custom selection"
read -p "Enter your choice (1-6): " choice

case $choice in
    1)
        # Run all experiments
        # ML-100k dataset - normal experiments
        run_experiment "normal" "ML-100k" "GD"
        run_experiment "normal" "ML-100k" "SGD"
        run_experiment "normal" "ML-100k" "ALS"
        run_experiment "normal" "ML-100k" "GLOCAL-K"
        
        # ML-1M dataset - normal experiments
        run_experiment "normal" "ML-1M" "GD"
        run_experiment "normal" "ML-1M" "SGD"
        run_experiment "normal" "ML-1M" "ALS"
        run_experiment "normal" "ML-1M" "GLOCAL-K"
        
        # ML-100k dataset - regularization experiments
        run_experiment "reg" "ML-100k" "GD"
        run_experiment "reg" "ML-100k" "SGD"
        run_experiment "reg" "ML-100k" "ALS"
        run_experiment "reg" "ML-100k" "GLOCAL-K"
        
        # ML-1M dataset - regularization experiments
        run_experiment "reg" "ML-1M" "GD"
        run_experiment "reg" "ML-1M" "SGD"
        run_experiment "reg" "ML-1M" "ALS"
        run_experiment "reg" "ML-1M" "GLOCAL-K"
        ;;
    2)
        # Run SGD on ML-100k only
        run_experiment "normal" "ML-100k" "SGD"
        run_experiment "reg" "ML-100k" "SGD"
        ;;
    3)
        # Run ALS on ML-100k only
        run_experiment "normal" "ML-100k" "ALS"
        run_experiment "reg" "ML-100k" "ALS"
        ;;
    4)
        # Run GLOCAL-K on ML-100k only
        run_experiment "normal" "ML-100k" "GLOCAL-K"
        run_experiment "reg" "ML-100k" "GLOCAL-K"
        ;;
    5)
        # Run GD on ML-100k only
        run_experiment "normal" "ML-100k" "GD"
        run_experiment "reg" "ML-100k" "GD"
        ;;
    6)
        # Custom selection
        echo "Select experiment type:"
        echo "1. Normal experiment"
        echo "2. Regularization experiment"
        echo "3. Both"
        read -p "Enter your choice (1-3): " exp_choice
        
        echo "Select dataset:"
        echo "1. ML-100k"
        echo "2. ML-1M"
        echo "3. Both"
        read -p "Enter your choice (1-3): " dataset_choice
        
        echo "Select model:"
        echo "1. GD"
        echo "2. SGD"
        echo "3. ALS"
        echo "4. GLOCAL-K"
        echo "5. All"
        read -p "Enter your choice (1-5): " model_choice
        
        # Process experiment type
        exp_types=()
        case $exp_choice in
            1) exp_types+=("normal") ;;
            2) exp_types+=("reg") ;;
            3) exp_types+=("normal" "reg") ;;
            *) echo "Invalid choice"; exit 1 ;;
        esac
        
        # Process dataset
        datasets=()
        case $dataset_choice in
            1) datasets+=("ML-100k") ;;
            2) datasets+=("ML-1M") ;;
            3) datasets+=("ML-100k" "ML-1M") ;;
            *) echo "Invalid choice"; exit 1 ;;
        esac
        
        # Process model
        models=()
        case $model_choice in
            1) models+=("GD") ;;
            2) models+=("SGD") ;;
            3) models+=("ALS") ;;
            4) models+=("GLOCAL-K") ;;
            5) models+=("GD" "SGD" "ALS" "GLOCAL-K") ;;
            *) echo "Invalid choice"; exit 1 ;;
        esac
        
        # Run selected experiments
        for exp_type in "${exp_types[@]}"; do
            for dataset in "${datasets[@]}"; do
                for model in "${models[@]}"; do
                    run_experiment "$exp_type" "$dataset" "$model"
                done
            done
        done
        ;;
    *)
        echo "Invalid choice"
        exit 1
        ;;
esac

# Generate report
echo "Do you want to generate a report now? (y/n)"
read -p "Enter your choice: " report_choice

if [ "$report_choice" = "y" ] || [ "$report_choice" = "Y" ]; then
    echo "Generating report..."
    python src/generate_report.py
    echo "Report generated at report.md"
    
    echo "Do you want to convert the report to PDF? (y/n)"
    read -p "Enter your choice: " pdf_choice
    
    if [ "$pdf_choice" = "y" ] || [ "$pdf_choice" = "Y" ]; then
        echo "Converting report to PDF..."
        pandoc report.md -o report.pdf --pdf-engine=xelatex -V geometry:margin=1in
        echo "PDF report generated at report.pdf"
    fi
fi

echo "All requested experiments completed!"