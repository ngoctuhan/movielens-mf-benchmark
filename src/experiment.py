import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from multiprocessing import Pool, cpu_count
from functools import partial
import json

from src.utils import (
    load_movielens_data, 
    preprocess_data, 
    evaluate_model, 
    plot_learning_curve, 
    plot_regularization_effect,
    save_results
)
from src.gradient_descent import GradientDescent
from src.sgd import SGD
from src.als import ALS
from src.glocal_k import GLOCAL_K

# Set random seed for reproducibility
np.random.seed(42)

# Create directories if they don't exist
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
os.makedirs('models', exist_ok=True)

def run_experiment(dataset_name, model_name, params):
    """
    Run experiment for a specific model and dataset
    
    Parameters:
    -----------
    dataset_name: str
        Name of the dataset ('ML-100k' or 'ML-1M')
    model_name: str
        Name of the model ('GD', 'SGD', 'ALS', 'GLOCAL-K')
    params: dict
        Model parameters
        
    Returns:
    --------
    results: dict
        Experiment results
    """
    print(f"\n{'='*50}")
    print(f"Running {model_name} on {dataset_name} with params: {params}")
    print(f"{'='*50}\n")
    
    # Load data
    train_data, test_data = load_movielens_data(dataset_name)
    
    # Preprocess data
    train_matrix, test_matrix, n_users, n_items, user_mapping, item_mapping = preprocess_data(train_data, test_data)
    
    print(f"Dataset: {dataset_name}")
    print(f"Number of users: {n_users}")
    print(f"Number of items: {n_items}")
    print(f"Training entries: {np.count_nonzero(train_matrix)}")
    print(f"Test entries: {np.count_nonzero(test_matrix)}")
    
    # Initialize model
    if model_name == 'GD':
        model = GradientDescent(**params)
    elif model_name == 'SGD':
        model = SGD(**params)
    elif model_name == 'ALS':
        model = ALS(**params)
    elif model_name == 'GLOCAL-K':
        model = GLOCAL_K(**params)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Train model
    start_time = time.time()
    model.fit(train_matrix, test_data, user_mapping, item_mapping, verbose=True)
    training_time = time.time() - start_time
    
    # Make predictions
    predictions = model.predict()
    
    # Evaluate model
    train_rmse, train_mae = evaluate_model(predictions, train_data, user_mapping, item_mapping)
    test_rmse, test_mae = evaluate_model(predictions, test_data, user_mapping, item_mapping)
    
    print(f"\nResults for {model_name} on {dataset_name}:")
    print(f"Training RMSE: {train_rmse:.4f}")
    print(f"Training MAE: {train_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Training time: {training_time:.2f} seconds")
    
    # Get training history
    history = model.get_training_history()
    
    # Plot learning curve
    if 'train_rmse' in history and 'test_rmse' in history:
        title = f"Learning Curve - {model_name} on {dataset_name}"
        xlabel = "Epoch" if model_name in ['GD', 'SGD', 'GLOCAL-K'] else "Iteration"
        ylabel = "RMSE"
        save_path = f"figures/{dataset_name}_{model_name}_learning_curve.png"
        plot_learning_curve(history['train_rmse'], history['test_rmse'], title, xlabel, ylabel, save_path)
    
    # Save model
    model_path = f"models/{dataset_name}_{model_name}.pkl"
    # np.save(model_path, {'user_factors': model.user_factors, 'item_factors': model.item_factors})
    
    # Return results
    results = {
        'dataset': dataset_name,
        'model': model_name,
        'params': params,
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'training_time': training_time,
        'history': history
    }
    
    return results

def run_regularization_experiment(dataset_name, model_name, base_params, reg_values):
    """
    Run experiment with different regularization values
    
    Parameters:
    -----------
    dataset_name: str
        Name of the dataset ('ML-100k' or 'ML-1M')
    model_name: str
        Name of the model ('GD', 'SGD', 'ALS', 'GLOCAL-K')
    base_params: dict
        Base model parameters
    reg_values: list
        Regularization values to try
        
    Returns:
    --------
    results: dict
        Experiment results
    """
    print(f"\n{'='*50}")
    print(f"Running regularization experiment for {model_name} on {dataset_name}")
    print(f"Regularization values: {reg_values}")
    print(f"{'='*50}\n")
    
    # Load data
    train_data, test_data = load_movielens_data(dataset_name)
    
    # Preprocess data
    train_matrix, test_matrix, n_users, n_items, user_mapping, item_mapping = preprocess_data(train_data, test_data)
    
    train_rmse_values = []
    test_rmse_values = []
    training_times = []
    
    for reg in reg_values:
        # Update regularization parameter
        params = base_params.copy()
        params['regularization'] = reg
        
        print(f"\nTrying regularization = {reg}")
        
        # Initialize model
        if model_name == 'GD':
            model = GradientDescent(**params)
        elif model_name == 'SGD':
            model = SGD(**params)
        elif model_name == 'ALS':
            model = ALS(**params)
        elif model_name == 'GLOCAL-K':
            model = GLOCAL_K(**params)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Train model
        start_time = time.time()
        model.fit(train_matrix, test_data, user_mapping, item_mapping, verbose=False)
        training_time = time.time() - start_time
        
        # Make predictions
        predictions = model.predict()
        
        # Evaluate model
        train_rmse, _ = evaluate_model(predictions, train_data, user_mapping, item_mapping)
        test_rmse, _ = evaluate_model(predictions, test_data, user_mapping, item_mapping)
        
        print(f"Regularization = {reg}: Train RMSE = {train_rmse:.4f}, Test RMSE = {test_rmse:.4f}, Time = {training_time:.2f}s")
        
        train_rmse_values.append(train_rmse)
        test_rmse_values.append(test_rmse)
        training_times.append(training_time)
    
    # Plot regularization effect
    title = f"Effect of Regularization - {model_name} on {dataset_name}"
    save_path = f"figures/{dataset_name}_{model_name}_regularization.png"
    plot_regularization_effect(reg_values, train_rmse_values, test_rmse_values, title, save_path)
    
    # Find best regularization value
    best_idx = np.argmin(test_rmse_values)
    best_reg = reg_values[best_idx]
    best_test_rmse = test_rmse_values[best_idx]
    
    print(f"\nBest regularization value: {best_reg}")
    print(f"Best test RMSE: {best_test_rmse:.4f}")
    
    # Return results
    results = {
        'dataset': dataset_name,
        'model': model_name,
        'reg_values': reg_values,
        'train_rmse_values': train_rmse_values,
        'test_rmse_values': test_rmse_values,
        'training_times': training_times,
        'best_reg': best_reg,
        'best_test_rmse': best_test_rmse
    }
    
    return results

def run_all_experiments():
    """
    Run all experiments
    """
    # Define datasets
    datasets = ['ML-100k', 'ML-1M']
    
    # Define models and their parameters
    models = {
        'GD': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'random_state': 42
        },
        'SGD': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'random_state': 42
        },
        'ALS': {
            'n_factors': 100,
            'regularization': 0.1,
            'n_iterations': 20,
            'random_state': 42
        },
        'GLOCAL-K': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'k': 5,
            'alpha': 0.5,
            'random_state': 42
        }
    }
    
    # Define regularization values to try
    reg_values = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    
    # Run experiments for each dataset and model
    all_results = []
    reg_results = []
    
    for dataset in datasets:
        for model_name, params in models.items():
            # Run main experiment
            result = run_experiment(dataset, model_name, params)
            all_results.append(result)
            
            # Save result
            result_filename = f"results/{dataset}_{model_name}_result.json"
            with open(result_filename, 'w') as f:
                # Convert numpy arrays to lists for JSON serialization
                serializable_result = {}
                for key, value in result.items():
                    if key == 'history':
                        serializable_history = {}
                        for hist_key, hist_value in value.items():
                            if isinstance(hist_value, np.ndarray):
                                serializable_history[hist_key] = hist_value.tolist()
                            else:
                                serializable_history[hist_key] = hist_value
                        serializable_result[key] = serializable_history
                    elif isinstance(value, np.ndarray):
                        serializable_result[key] = value.tolist()
                    elif isinstance(value, np.float64) or isinstance(value, np.float32):
                        serializable_result[key] = float(value)
                    else:
                        serializable_result[key] = value
                json.dump(serializable_result, f, indent=4)
            
            # Run regularization experiment
            reg_result = run_regularization_experiment(dataset, model_name, params, reg_values)
            reg_results.append(reg_result)
            
            # Save regularization result
            reg_result_filename = f"results/{dataset}_{model_name}_reg_result.json"
            with open(reg_result_filename, 'w') as f:
                # Convert numpy arrays to lists for JSON serialization
                serializable_result = {}
                for key, value in reg_result.items():
                    if isinstance(value, np.ndarray):
                        serializable_result[key] = value.tolist()
                    elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.float64):
                        serializable_result[key] = [float(v) for v in value]
                    elif isinstance(value, np.float64) or isinstance(value, np.float32):
                        serializable_result[key] = float(value)
                    else:
                        serializable_result[key] = value
                json.dump(serializable_result, f, indent=4)
    
    # Create summary table
    summary_data = []
    for result in all_results:
        summary_data.append({
            'Dataset': result['dataset'],
            'Model': result['model'],
            'Train RMSE': result['train_rmse'],
            'Test RMSE': result['test_rmse'],
            'Training Time (s)': result['training_time']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('results/summary.csv', index=False)
    print("\nSummary:")
    print(summary_df)
    
    # Create regularization summary table
    reg_summary_data = []
    for result in reg_results:
        reg_summary_data.append({
            'Dataset': result['dataset'],
            'Model': result['model'],
            'Best Regularization': result['best_reg'],
            'Best Test RMSE': result['best_test_rmse']
        })
    
    reg_summary_df = pd.DataFrame(reg_summary_data)
    reg_summary_df.to_csv('results/reg_summary.csv', index=False)
    print("\nRegularization Summary:")
    print(reg_summary_df)

def run_parallel_experiments():
    """
    Run experiments in parallel using multiprocessing
    """
    # Define datasets
    datasets = ['ML-100k', 'ML-1M']
    
    # Define models and their parameters
    models = {
        'GD': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'random_state': 42
        },
        'SGD': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'random_state': 42
        },
        'ALS': {
            'n_factors': 100,
            'regularization': 0.1,
            'n_iterations': 20,
            'random_state': 42
        },
        'GLOCAL-K': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'k': 5,
            'alpha': 0.5,
            'random_state': 42
        }
    }
    
    # Define regularization values to try
    reg_values = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    
    # Create experiment configurations
    experiment_configs = []
    for dataset in datasets:
        for model_name, params in models.items():
            experiment_configs.append((dataset, model_name, params))
    
    # Run experiments in parallel
    num_processes = min(len(experiment_configs), cpu_count())
    print(f"Running {len(experiment_configs)} experiments using {num_processes} processes")
    
    with Pool(processes=num_processes) as pool:
        all_results = pool.starmap(run_experiment, experiment_configs)
    
    # Save all results
    for result in all_results:
        dataset = result['dataset']
        model_name = result['model']
        
        # Save result
        result_filename = f"results/{dataset}_{model_name}_result.json"
        with open(result_filename, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_result = {}
            for key, value in result.items():
                if key == 'history':
                    serializable_history = {}
                    for hist_key, hist_value in value.items():
                        if isinstance(hist_value, np.ndarray):
                            serializable_history[hist_key] = hist_value.tolist()
                        else:
                            serializable_history[hist_key] = hist_value
                    serializable_result[key] = serializable_history
                elif isinstance(value, np.ndarray):
                    serializable_result[key] = value.tolist()
                elif isinstance(value, np.float64) or isinstance(value, np.float32):
                    serializable_result[key] = float(value)
                else:
                    serializable_result[key] = value
            json.dump(serializable_result, f, indent=4)
    
    # Create regularization experiment configurations
    reg_experiment_configs = []
    for dataset in datasets:
        for model_name, params in models.items():
            reg_experiment_configs.append((dataset, model_name, params, reg_values))
    
    # Run regularization experiments in parallel
    with Pool(processes=num_processes) as pool:
        reg_results = pool.starmap(run_regularization_experiment, reg_experiment_configs)
    
    # Save regularization results
    for result in reg_results:
        dataset = result['dataset']
        model_name = result['model']
        
        # Save regularization result
        reg_result_filename = f"results/{dataset}_{model_name}_reg_result.json"
        with open(reg_result_filename, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_result = {}
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    serializable_result[key] = value.tolist()
                elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.float64):
                    serializable_result[key] = [float(v) for v in value]
                elif isinstance(value, np.float64) or isinstance(value, np.float32):
                    serializable_result[key] = float(value)
                else:
                    serializable_result[key] = value
            json.dump(serializable_result, f, indent=4)
    
    # Create summary table
    summary_data = []
    for result in all_results:
        summary_data.append({
            'Dataset': result['dataset'],
            'Model': result['model'],
            'Train RMSE': result['train_rmse'],
            'Test RMSE': result['test_rmse'],
            'Training Time (s)': result['training_time']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('results/summary.csv', index=False)
    print("\nSummary:")
    print(summary_df)
    
    # Create regularization summary table
    reg_summary_data = []
    for result in reg_results:
        reg_summary_data.append({
            'Dataset': result['dataset'],
            'Model': result['model'],
            'Best Regularization': result['best_reg'],
            'Best Test RMSE': result['best_test_rmse']
        })
    
    reg_summary_df = pd.DataFrame(reg_summary_data)
    reg_summary_df.to_csv('results/reg_summary.csv', index=False)
    print("\nRegularization Summary:")
    print(reg_summary_df)

if __name__ == "__main__":
    # Run experiments in parallel
    run_parallel_experiments()