import os
import sys
import time
from src.experiment import run_parallel_experiments
from src.generate_report import generate_report

def main():
    """
    Main function to run experiments and generate report
    """
    # Create necessary directories if they don't exist
    for directory in ['results', 'figures']:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")
    
    # Run experiments
    print("Starting experiments...")
    start_time = time.time()
    run_parallel_experiments()
    end_time = time.time()
    print(f"Experiments completed in {end_time - start_time:.2f} seconds")
    
    # Generate report
    print("\nGenerating report...")
    generate_report()
    print("\nExperiment and report generation completed successfully!")
    print("Please check 'report.md' for the full report.")

if __name__ == "__main__":
    main()